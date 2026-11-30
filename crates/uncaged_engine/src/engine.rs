//! Turn orchestration: parse the request, run the configured provider, and
//! sequence the `ResponseEvent`s Warp's Agent Mode expects.
//!
//! The engine is per-turn and stateless: Warp's client owns the cross-turn tool
//! loop, so each call here is "take a request, stream one assistant turn (text
//! plus tool calls), finish". When the client executes the tool calls it issues
//! a fresh request, which is just another call into here.

use std::collections::HashMap;
use std::collections::HashSet;

use futures::StreamExt as _;
use futures::channel::mpsc;
use futures::stream::BoxStream;

use crate::config::UncagedConfig;
use crate::model::Conversation;
use crate::model::NeutralMsg;
use crate::proto::api;
use crate::providers;
use crate::providers::ProviderEvent;
use crate::request_parse;
use crate::system_prompt;
use crate::tools::BUILTIN_READ_SHELL_OUTPUT;
use crate::tools::BUILTIN_TRANSFER_TO_USER;
use crate::tools::CommandState;
use crate::tools::ToolRegistry;
use crate::tools::command_state;
use crate::tools::decode_input_result;
use crate::tools::transfer_to_user;
use crate::tools::wait_for;
use crate::wire;

/// Output type matching the seam's expectation, minus the crate-specific error
/// (the seam maps `anyhow::Error` into its own `Error`).
pub type EngineStream = BoxStream<'static, Result<api::ResponseEvent, anyhow::Error>>;

/// Run a single Agent Mode turn against the configured local backend.
pub fn run_turn(config: &UncagedConfig, request: &api::Request) -> EngineStream {
    run_turn_with(request, |conversation_id| {
        providers::build(config, conversation_id)
    })
}

/// [`run_turn`] against the provider `build_provider` returns for the
/// conversation's id (so tests can supply their own).
pub(crate) fn run_turn_with(
    request: &api::Request,
    build_provider: impl FnOnce(&str) -> Box<dyn providers::Provider>,
) -> EngineStream {
    let parsed = request_parse::parse(request);
    let subagents = plan_subagents(&parsed);
    let registry = ToolRegistry::build(request, subagents.target.is_some());
    let system = system_prompt::build(request, &registry.specs);

    let conversation = Conversation {
        system_prompt: system,
        messages: parsed.messages,
        tools: registry.specs.clone(),
    };

    let provider = build_provider(&parsed.conversation_id);
    let (tx, rx) = mpsc::unbounded();

    let target_task_id = parsed.target_task_id.clone();
    let conversation_id = parsed.conversation_id.clone();
    let call_tasks = parsed.call_tasks;
    let new_user_queries = parsed.new_user_queries;
    let new_tool_results = parsed.new_tool_results;

    tokio::spawn(async move {
        drive(
            provider,
            registry,
            conversation,
            conversation_id,
            target_task_id,
            TurnTasks {
                new_tool_results,
                call_tasks,
                new_user_queries,
                subagents,
            },
            tx,
        )
        .await;
    });

    rx.boxed()
}

/// Which tasks a turn's messages go to.
struct TurnTasks {
    new_tool_results: Vec<api::request::input::ToolCallResult>,
    /// The task each tool call is in, by tool-call id.
    call_tasks: HashMap<String, String>,
    new_user_queries: Vec<api::message::UserQuery>,
    subagents: SubagentPlan,
}

/// What a turn does with CLI subagents. A command still running after the
/// client stops waiting is handed to a subagent, the way Warp's own server
/// does: the follow-up tool calls go in the subagent's subtask, and the client
/// shows them on the command's block, with the approval prompt for typing into
/// it.
#[derive(Debug, Default, PartialEq)]
struct SubagentPlan {
    /// Subagents to end, each with how its command ended.
    close: Vec<(request_parse::CliSubtask, String)>,
    /// The subagent the reply goes to, if any.
    target: Option<SubagentTarget>,
    /// Whether the reply answers the user's message to that subagent.
    answers_user: bool,
}

#[derive(Debug, PartialEq)]
enum SubagentTarget {
    Existing(request_parse::CliSubtask),
    /// A new subagent for a command, starting from `payload`.
    New {
        command_id: String,
        payload: String,
    },
}

fn plan_subagents(parsed: &request_parse::ParsedHistory) -> SubagentPlan {
    use request_parse::UserQueryTarget;

    // What this request's results say about the commands they're for.
    let mut running: Vec<String> = Vec::new();
    let mut ended: HashSet<String> = HashSet::new();
    let mut latest: HashMap<String, String> = HashMap::new();
    for result in &parsed.new_tool_results {
        let (command_id, is_running) = match command_state(result) {
            Some(CommandState::Running(id)) => (id, true),
            Some(CommandState::Ended(Some(id))) => (id, false),
            // The result doesn't say which command (it's gone): the call does,
            // or the subagent it's in.
            Some(CommandState::Ended(None)) => {
                let call_id = &result.tool_call_id;
                let subagent_command = || {
                    let task_id = parsed.call_tasks.get(call_id)?;
                    parsed
                        .cli_subtasks
                        .iter()
                        .find(|subtask| subtask.task_id == *task_id)
                        .map(|subtask| &subtask.command_id)
                };
                match parsed.call_commands.get(call_id).or_else(subagent_command) {
                    Some(id) => (id.clone(), false),
                    None => continue,
                }
            }
            None => continue,
        };
        if command_id.is_empty() {
            continue;
        }
        running.retain(|id| *id != command_id);
        if is_running {
            ended.remove(&command_id);
            running.push(command_id.clone());
        } else {
            ended.insert(command_id.clone());
        }
        latest.insert(command_id, decode_input_result(result).content);
    }

    // A message from the user to the agent takes the conversation back from
    // any subagent; otherwise a subagent lasts until its command ends.
    let to_agent = parsed.user_query == Some(UserQueryTarget::Agent);
    let mut plan = SubagentPlan::default();
    let mut kept = Vec::new();
    for subtask in &parsed.cli_subtasks {
        if ended.contains(&subtask.command_id) {
            let how = latest
                .get(&subtask.command_id)
                .map(String::as_str)
                .unwrap_or("The command finished.");
            plan.close
                .push((subtask.clone(), ended_subagent(subtask, how)));
        } else if to_agent {
            let how = format!(
                "Stopped following command {id} when the user sent a new message. If it's \
                 still running, use `{BUILTIN_READ_SHELL_OUTPUT}` with command_id \"{id}\" to \
                 check on it.",
                id = subtask.command_id,
            );
            plan.close
                .push((subtask.clone(), ended_subagent(subtask, &how)));
        } else {
            kept.push(subtask);
        }
    }
    let existing = |command_id: &str| {
        kept.iter()
            .rev()
            .find(|subtask| subtask.command_id == command_id)
            .map(|subtask| SubagentTarget::Existing((*subtask).clone()))
    };

    plan.target = match &parsed.user_query {
        Some(UserQueryTarget::Agent) => None,
        // The user asked about a command the agent isn't following yet.
        Some(UserQueryTarget::NewCliSubagent { command_id, brief }) => {
            Some(existing(command_id).unwrap_or_else(|| SubagentTarget::New {
                command_id: command_id.clone(),
                payload: brief.clone(),
            }))
        }
        // The user wrote to the subagent, or a command reported back.
        Some(UserQueryTarget::CliSubagent) | None => match running.last() {
            Some(command_id) => Some(existing(command_id).unwrap_or_else(|| SubagentTarget::New {
                command_id: command_id.clone(),
                payload: String::new(),
            })),
            // Nothing new about the command (the subagent used another tool):
            // keep going where the last subagent left off.
            None => kept
                .last()
                .map(|subtask| SubagentTarget::Existing((*subtask).clone())),
        },
    };
    plan.answers_user = plan.target.is_some()
        && matches!(
            parsed.user_query,
            Some(UserQueryTarget::CliSubagent | UserQueryTarget::NewCliSubagent { .. })
        );
    plan
}

/// How a subagent ended, after what was said in it: the client stops sending
/// its subtask, so this is all later requests have of it.
fn ended_subagent(subtask: &request_parse::CliSubtask, how: &str) -> String {
    if subtask.transcript.is_empty() {
        how.to_string()
    } else {
        format!(
            "While following command {id}:\n{transcript}\n\n{how}",
            id = subtask.command_id,
            transcript = subtask.transcript,
        )
    }
}

async fn drive(
    provider: Box<dyn providers::Provider>,
    registry: ToolRegistry,
    conversation: Conversation,
    conversation_id: String,
    root_task_id: Option<String>,
    turn: TurnTasks,
    tx: mpsc::UnboundedSender<Result<api::ResponseEvent, anyhow::Error>>,
) {
    let request_id = request_parse::new_id();
    let run_id = request_parse::new_id();
    let TurnTasks {
        new_tool_results,
        call_tasks,
        new_user_queries,
        subagents,
    } = turn;

    // 1. Stream init.
    let _ = tx.unbounded_send(Ok(wire::init_event(&conversation_id, &request_id, &run_id)));

    // 2. Resolve the root task, creating one if needed.
    let root_task_id = match root_task_id {
        Some(id) => id,
        None => {
            let id = request_parse::new_id();
            let _ = tx.unbounded_send(Ok(wire::client_actions(vec![wire::create_task(&id)])));
            id
        }
    };

    // 3. Record the tool results this request brought in the task, right after
    //    their tool calls, so later requests replay each call with its result.
    if !new_tool_results.is_empty() {
        let actions = new_tool_results
            .iter()
            .map(|result| {
                let message_id = request_parse::new_id();
                let task_id = call_tasks
                    .get(&result.tool_call_id)
                    .unwrap_or(&root_task_id);
                wire::add_message(task_id, wire::tool_call_result_message(&message_id, result))
            })
            .collect();
        let _ = tx.unbounded_send(Ok(wire::client_actions(actions)));
    }

    // 4. End subagents whose command is done (or that the user's message
    //    takes over from). Then hand a still-running command to a subagent.
    //    The reply goes to that subagent, or to the root, after the user's
    //    message, which is recorded there so later requests replay it.
    let mut actions = Vec::new();
    for (subtask, payload) in &subagents.close {
        let message_id = request_parse::new_id();
        actions.push(wire::add_message(
            &root_task_id,
            wire::subagent_result_message(&message_id, &subtask.call_id, payload),
        ));
    }
    // The reply's task, and if it's a subagent's, the subagent call and the
    // command it follows.
    let answers_user = subagents.answers_user;
    let (task_id, subagent) = match subagents.target {
        Some(SubagentTarget::Existing(subtask)) => {
            (subtask.task_id, Some((subtask.call_id, subtask.command_id)))
        }
        Some(SubagentTarget::New {
            command_id,
            payload,
        }) => {
            let subtask_id = request_parse::new_id();
            let message_id = request_parse::new_id();
            let call_id = request_parse::new_id();
            actions.push(wire::add_message(
                &root_task_id,
                wire::cli_subagent_call_message(
                    &message_id,
                    &call_id,
                    &subtask_id,
                    &command_id,
                    &payload,
                ),
            ));
            actions.push(wire::create_subtask(&subtask_id, &root_task_id));
            (subtask_id, Some((call_id, command_id)))
        }
        None => (root_task_id.clone(), None),
    };
    for query in new_user_queries {
        let message_id = request_parse::new_id();
        actions.push(wire::add_message(
            &task_id,
            wire::user_query_message(&message_id, query),
        ));
    }
    if !actions.is_empty() {
        let _ = tx.unbounded_send(Ok(wire::client_actions(actions)));
    }

    // 4. Stream the assistant turn.
    let assistant_message_id = request_parse::new_id();
    let mut started_text = false;
    let mut reply_text = String::new();
    let mut called_tool = false;
    // Tool-call ids must be unique across the conversation: results are paired
    // with their calls by id, and some backends number calls per response, so
    // they reuse ids ("run_shell_command:1") from turn to turn.
    let mut tool_call_ids = used_tool_call_ids(&conversation);

    let mut events = provider.stream(conversation);
    while let Some(event) = events.next().await {
        match event {
            ProviderEvent::TextDelta(delta) => {
                if delta.is_empty() {
                    continue;
                }
                reply_text.push_str(&delta);
                let action = if started_text {
                    wire::append_text(&task_id, &assistant_message_id, &delta)
                } else {
                    started_text = true;
                    wire::add_message(
                        &task_id,
                        wire::agent_text_message(&assistant_message_id, &delta),
                    )
                };
                let _ = tx.unbounded_send(Ok(wire::client_actions(vec![action])));
            }
            ProviderEvent::ToolCall { id, name, input } => match registry.encode(&name, &input) {
                Some(tool) => {
                    let id = if id.is_empty() || tool_call_ids.contains(&id) {
                        request_parse::new_id()
                    } else {
                        id
                    };
                    tool_call_ids.insert(id.clone());
                    called_tool = true;
                    let message_id = request_parse::new_id();
                    let message = wire::tool_call_message(&message_id, &id, tool);
                    let _ = tx.unbounded_send(Ok(wire::client_actions(vec![wire::add_message(
                        &task_id, message,
                    )])));
                }
                None => {
                    tracing::warn!(
                        "uncaged: model called unknown tool `{name}` or gave it invalid arguments, ignoring"
                    );
                }
            },
            ProviderEvent::Done => break,
            ProviderEvent::Error(message) => {
                let _ = tx.unbounded_send(Ok(wire::finished_error(message)));
                return;
            }
        }
    }

    // 5. A subagent that stops without a next step would leave the command
    //    marked as followed, with nothing following it. If it was answering
    //    the user, it goes back to waiting for the command. Otherwise, hand
    //    the command to the user, with what the model said; failing that, end
    //    the subagent.
    if let (Some((call_id, command_id)), false) = (subagent, called_tool) {
        let reason = match reply_text.trim() {
            "" => "The agent stopped following this command.",
            text => text,
        };
        let message_id = request_parse::new_id();
        let action = if answers_user {
            let tool_call_id = request_parse::new_id();
            wire::add_message(
                &task_id,
                wire::tool_call_message(&message_id, &tool_call_id, wait_for(&command_id)),
            )
        } else if registry.offers(BUILTIN_TRANSFER_TO_USER) {
            let tool_call_id = request_parse::new_id();
            wire::add_message(
                &task_id,
                wire::tool_call_message(&message_id, &tool_call_id, transfer_to_user(reason)),
            )
        } else {
            wire::add_message(
                &root_task_id,
                wire::subagent_result_message(&message_id, &call_id, reason),
            )
        };
        let _ = tx.unbounded_send(Ok(wire::client_actions(vec![action])));
    }

    // 6. Finish.
    let _ = tx.unbounded_send(Ok(wire::finished_done()));
}

/// The ids of the tool calls already in `conversation`.
fn used_tool_call_ids(conversation: &Conversation) -> HashSet<String> {
    conversation
        .messages
        .iter()
        .flat_map(|message| match message {
            NeutralMsg::Assistant { tool_uses, .. } => tool_uses.as_slice(),
            NeutralMsg::User(_) | NeutralMsg::ToolResults(_) => &[],
        })
        .map(|call| call.id.clone())
        .collect()
}
