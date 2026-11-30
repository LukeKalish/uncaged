//! Lower a `warp_multi_agent_api::Request` into the neutral conversation.
//!
//! History lives in `task_context.tasks[].messages`; the latest user turn and
//! freshly-executed tool results arrive in `input`. The two can overlap (the
//! just-typed query may already be in the task, tool results may not be yet),
//! so we dedupe by content/id to present each turn to the model exactly once.

use std::collections::HashMap;
use std::collections::HashSet;

use crate::model::Conversation;
use crate::model::NeutralMsg;
use crate::model::answer_tool_calls;
use crate::proto::api;
use crate::tools::cli_subagent_as_tool_call;
use crate::tools::decode_history_result;
use crate::tools::decode_input_result;
use crate::tools::decode_tool_call;
use crate::tools::followed_command_id;
use crate::tools::running_command_brief;

pub struct ParsedHistory {
    pub messages: Vec<NeutralMsg>,
    /// The conversation's root task, if one already exists.
    pub target_task_id: Option<String>,
    /// CLI subagents still following a command (their subtasks came with the
    /// request), oldest first.
    pub cli_subtasks: Vec<CliSubtask>,
    /// The task each tool call in the history is in, by tool-call id.
    pub call_tasks: HashMap<String, String>,
    /// The command each history call follows up on, by tool-call id.
    pub call_commands: HashMap<String, String>,
    /// Who the user's message is for, if they sent one (rather than only tool
    /// results).
    pub user_query: Option<UserQueryTarget>,
    /// The user's messages this request brought that aren't in the task yet.
    /// The engine adds them to the task, so later requests replay them: the
    /// client only sends a message once, with the request it starts.
    pub new_user_queries: Vec<api::message::UserQuery>,
    /// Round-tripped to the client in `StreamInit`.
    pub conversation_id: String,
    /// Tool results that arrived in `input` and aren't in the task history
    /// yet. The engine adds them to the task, so later requests replay each
    /// tool call with its result.
    pub new_tool_results: Vec<api::request::input::ToolCallResult>,
}

pub fn parse(request: &api::Request) -> ParsedHistory {
    // Reuse Conversation's coalescing logic as a message builder.
    let mut builder = Conversation {
        system_prompt: String::new(),
        messages: Vec::new(),
        tools: Vec::new(),
    };

    let mut seen_result_ids: HashSet<String> = HashSet::new();
    let mut new_tool_results = Vec::new();

    // --- history ---
    // The client sends the root task and any subtask still in progress, in no
    // particular order. Walk from the root; a subtask's messages stand where
    // its subagent call is.
    let tasks: &[api::Task] = request
        .task_context
        .as_ref()
        .map(|context| context.tasks.as_slice())
        .unwrap_or_default();
    let root = tasks
        .iter()
        .find(|task| parent_task_id(task).is_empty())
        .or(tasks.first());
    let mut walk = TaskWalk {
        tasks: tasks.iter().map(|task| (task.id.as_str(), task)).collect(),
        lowered: HashSet::new(),
        builder: &mut builder,
        seen_result_ids: &mut seen_result_ids,
        cli_subtasks: Vec::new(),
        call_tasks: HashMap::new(),
        call_commands: HashMap::new(),
    };
    if let Some(root) = root {
        walk.lower_task(root);
    }
    // Defensive: a task the walk didn't reach still counts as history.
    for task in tasks {
        if !walk.lowered.contains(task.id.as_str()) {
            walk.lower_task(task);
        }
    }
    let TaskWalk {
        cli_subtasks,
        call_tasks,
        call_commands,
        ..
    } = walk;
    let target_task_id = root.map(|task| task.id.clone()).filter(|id| !id.is_empty());

    // --- the new input turn ---
    let (mut new_user_queries, user_query) = request
        .input
        .as_ref()
        .map(input_user_queries)
        .unwrap_or_default();
    // Defensive: the same message again, attachments and all (they carry when
    // it was sent), is one the task already has, so it isn't recorded or shown
    // twice.
    let resent = matches!(
        (
            root.and_then(|task| task.messages.last())
                .and_then(|message| message.message.as_ref()),
            new_user_queries.first(),
        ),
        (Some(api::message::Message::UserQuery(last)), Some(query)) if last == query
    );
    if resent {
        new_user_queries.clear();
    }
    if let Some(input) = &request.input {
        lower_input(
            input,
            resent,
            &mut builder,
            &mut seen_result_ids,
            &mut new_tool_results,
        );
    }

    let conversation_id = request
        .metadata
        .as_ref()
        .map(|m| m.conversation_id.clone())
        .filter(|id| !id.is_empty())
        .unwrap_or_else(new_id);

    ParsedHistory {
        messages: answer_tool_calls(builder.messages),
        target_task_id,
        cli_subtasks,
        call_tasks,
        call_commands,
        user_query,
        new_user_queries,
        conversation_id,
        new_tool_results,
    }
}

/// A CLI subagent the engine handed a running command to: tool calls that
/// follow up on the command go in its subtask, where the client shows them on
/// the command's block.
#[derive(Clone, Debug, PartialEq)]
pub struct CliSubtask {
    pub task_id: String,
    pub command_id: String,
    /// The subagent call in the parent task; its result ends the subagent.
    pub call_id: String,
    /// What the user and the agent said in it, one line each. The client
    /// stops sending a subtask once it ends, so this goes in how it ended.
    pub transcript: String,
}

/// Who the user's message is for.
#[derive(Clone, Debug, PartialEq)]
pub enum UserQueryTarget {
    /// The agent: it takes the conversation back from any subagent.
    Agent,
    /// The subagent following the command: the client sends the message there
    /// while the agent is following the command the user is looking at.
    CliSubagent,
    /// A new subagent for a command the agent isn't following: the user asked
    /// about it while it runs. The client has started the subtask and waits for
    /// the server's to replace it.
    NewCliSubagent {
        command_id: String,
        /// What the model is told about the command.
        brief: String,
    },
}

fn parent_task_id(task: &api::Task) -> &str {
    task.dependencies
        .as_ref()
        .map(|dependencies| dependencies.parent_task_id.as_str())
        .unwrap_or_default()
}

/// A CLI subagent call: its subtask, command, and what it starts from.
struct CliSubagentCall<'a> {
    task_id: &'a str,
    command_id: &'a str,
    payload: &'a str,
}

fn cli_subagent(call: &api::message::ToolCall) -> Option<CliSubagentCall<'_>> {
    use api::message::tool_call::Tool;
    use api::message::tool_call::subagent::Metadata;
    match &call.tool {
        Some(Tool::Subagent(subagent)) => match &subagent.metadata {
            Some(Metadata::Cli(cli)) if !subagent.task_id.is_empty() => Some(CliSubagentCall {
                task_id: &subagent.task_id,
                command_id: &cli.command_id,
                payload: &subagent.payload,
            }),
            _ => None,
        },
        _ => None,
    }
}

/// What the user and the agent said in `task`, one line each.
fn transcript(task: &api::Task) -> String {
    use api::message::Message as M;
    task.messages
        .iter()
        .filter_map(|message| match &message.message {
            Some(M::UserQuery(query)) if !query.query.is_empty() => {
                Some(format!("User: {}", query.query))
            }
            Some(M::AgentOutput(output)) if !output.text.trim().is_empty() => {
                Some(format!("You: {}", output.text.trim()))
            }
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Walks the tasks a request carries, lowering their messages in order.
struct TaskWalk<'a, 'b> {
    tasks: HashMap<&'a str, &'a api::Task>,
    lowered: HashSet<&'a str>,
    builder: &'b mut Conversation,
    seen_result_ids: &'b mut HashSet<String>,
    cli_subtasks: Vec<CliSubtask>,
    call_tasks: HashMap<String, String>,
    call_commands: HashMap<String, String>,
}

impl<'a> TaskWalk<'a, '_> {
    fn lower_task(&mut self, task: &'a api::Task) {
        use api::message::Message as M;
        use api::message::tool_call_result::Result as R;
        if !self.lowered.insert(task.id.as_str()) {
            return;
        }
        // The subagent calls this task has an answer for.
        let answered: HashSet<&str> = task
            .messages
            .iter()
            .filter_map(|message| match &message.message {
                Some(M::ToolCallResult(result)) => Some(result.tool_call_id.as_str()),
                _ => None,
            })
            .collect();
        // CLI subagent calls, and the command of those whose subtask is done
        // (the client no longer sends it).
        let mut cli_calls: HashMap<&str, Option<&str>> = HashMap::new();

        for message in &task.messages {
            match &message.message {
                Some(M::ToolCall(call)) => {
                    if let Some(subagent) = cli_subagent(call) {
                        let call_id = call.tool_call_id.as_str();
                        match self.tasks.get(subagent.task_id).copied() {
                            Some(subtask) => {
                                cli_calls.insert(call_id, None);
                                if !subagent.payload.is_empty() {
                                    self.builder.push_user(subagent.payload);
                                }
                                self.lower_task(subtask);
                                if !answered.contains(call_id) {
                                    self.cli_subtasks.push(CliSubtask {
                                        task_id: subagent.task_id.to_string(),
                                        command_id: subagent.command_id.to_string(),
                                        call_id: call_id.to_string(),
                                        transcript: transcript(subtask),
                                    });
                                }
                            }
                            None => {
                                cli_calls.insert(call_id, Some(subagent.command_id));
                            }
                        }
                        continue;
                    }
                    self.call_tasks
                        .insert(call.tool_call_id.clone(), task.id.clone());
                    if let Some(command_id) = followed_command_id(call) {
                        self.call_commands
                            .insert(call.tool_call_id.clone(), command_id.to_string());
                    }
                }
                Some(M::ToolCallResult(result)) => {
                    if let (Some(R::Subagent(subagent)), Some(done)) =
                        (&result.result, cli_calls.get(result.tool_call_id.as_str()))
                    {
                        // A subtask that came with the request was lowered in
                        // place; one that's done shows as how it ended.
                        if let Some(command_id) = done {
                            let (call, result) = cli_subagent_as_tool_call(
                                &result.tool_call_id,
                                command_id,
                                &subagent.payload,
                            );
                            self.builder.push_tool_use(call);
                            self.seen_result_ids.insert(result.id.clone());
                            self.builder.push_tool_result(result);
                        }
                        continue;
                    }
                }
                _ => {}
            }
            lower_history_message(message, self.builder, self.seen_result_ids);
        }
    }
}

/// The user's messages in `input`, as task messages, and who they're for. The
/// first carries what the user attached (and the environment the request came
/// from).
// The deprecated `UserQuery` direct input form is still handled.
#[allow(deprecated)]
fn input_user_queries(
    input: &api::request::Input,
) -> (Vec<api::message::UserQuery>, Option<UserQueryTarget>) {
    use api::request::input::Type;
    use api::request::input::user_inputs::user_input::Input as I;
    let mut queries: Vec<&api::request::input::UserQuery> = Vec::new();
    let mut new_subagent = None;
    match &input.r#type {
        Some(Type::UserInputs(user_inputs)) => {
            for item in &user_inputs.inputs {
                match &item.input {
                    Some(I::UserQuery(query)) => queries.push(query),
                    Some(I::CliAgentUserQuery(cli)) => {
                        queries.extend(&cli.user_query);
                        if new_subagent.is_none() {
                            new_subagent = cli.running_command.as_ref().and_then(|running| {
                                let (command_id, brief) = running_command_brief(running)?;
                                Some(UserQueryTarget::NewCliSubagent { command_id, brief })
                            });
                        }
                    }
                    _ => {}
                }
            }
        }
        Some(Type::UserQuery(query)) => queries.push(query),
        _ => {}
    }
    queries.retain(|query| !query.query.is_empty());
    let target = new_subagent.or_else(|| {
        let for_subagent =
            |query: &&api::request::input::UserQuery| query.intended_agent() == api::AgentType::Cli;
        match queries.first() {
            None => None,
            Some(_) if queries.iter().any(for_subagent) => Some(UserQueryTarget::CliSubagent),
            Some(_) => Some(UserQueryTarget::Agent),
        }
    });
    let queries = queries
        .into_iter()
        .enumerate()
        .map(|(i, query)| api::message::UserQuery {
            query: query.query.clone(),
            context: if i == 0 { input.context.clone() } else { None },
            referenced_attachments: query.referenced_attachments.clone(),
            mode: query.mode,
            intended_agent: query.intended_agent,
        })
        .collect();
    (queries, target)
}

fn lower_history_message(
    message: &api::Message,
    builder: &mut Conversation,
    seen_result_ids: &mut HashSet<String>,
) {
    use api::message::Message as M;
    match &message.message {
        Some(M::UserQuery(uq)) => {
            // What the user attached to it, as when it was first sent.
            if let Some(ctx) = &uq.context {
                lower_attached_context(ctx, builder);
            }
            builder.push_user(uq.query.clone());
        }
        Some(M::AgentOutput(ao)) => {
            if !ao.text.is_empty() {
                builder.push_assistant_text(ao.text.clone());
            }
        }
        Some(M::ToolCall(tc)) => builder.push_tool_use(decode_tool_call(tc)),
        Some(M::ToolCallResult(tr)) => {
            let result = decode_history_result(tr);
            seen_result_ids.insert(result.id.clone());
            builder.push_tool_result(result);
        }
        // Reasoning, summaries, todos, server events, etc. are not replayed to
        // the model — they aren't part of the user-visible turn contract.
        _ => {}
    }
}

// The deprecated `UserQuery` / `ToolCallResult` direct input forms are still
// handled for robustness against older request shapes; allow their use here.
#[allow(deprecated)]
fn lower_input(
    input: &api::request::Input,
    // The user's message is already in the history.
    resent: bool,
    builder: &mut Conversation,
    seen_result_ids: &mut HashSet<String>,
    new_tool_results: &mut Vec<api::request::input::ToolCallResult>,
) {
    // Attached context — terminal blocks the user pinned via "Attach as agent
    // context", plus any selected text or files — rides on `input.context`
    // alongside the environment bits (cwd/git/os/rules, which the system prompt
    // already folds in). Surface the *attachments* here so the model can actually
    // see them. `push_user` coalesces, so these merge with the query below into a
    // single user turn (keeps the backends' strict user/assistant alternation intact).
    //
    // Tool results go first, though: they answer the tool calls that end the
    // history, and backends need each result right after its call. A query
    // that brings in finished results can also carry attachments.
    use api::request::input::Type;
    use api::request::input::user_inputs::user_input::Input as I;
    match &input.r#type {
        Some(Type::UserInputs(user_inputs)) => {
            for item in &user_inputs.inputs {
                if let Some(I::ToolCallResult(tr)) = &item.input {
                    push_input_result(builder, tr, seen_result_ids, new_tool_results);
                }
            }
        }
        // Deprecated direct form, still handled defensively.
        Some(Type::ToolCallResult(tr)) => {
            push_input_result(builder, tr, seen_result_ids, new_tool_results)
        }
        _ => {}
    }

    if resent {
        return;
    }
    if let Some(ctx) = &input.context {
        lower_attached_context(ctx, builder);
    }

    match &input.r#type {
        Some(Type::UserInputs(user_inputs)) => {
            for item in &user_inputs.inputs {
                match &item.input {
                    Some(I::UserQuery(uq)) => push_user_deduped(builder, &uq.query),
                    // A message about a command running in the terminal.
                    Some(I::CliAgentUserQuery(cli)) => {
                        if let Some((_, brief)) =
                            cli.running_command.as_ref().and_then(running_command_brief)
                        {
                            push_user_deduped(builder, &brief);
                        }
                        if let Some(uq) = &cli.user_query {
                            push_user_deduped(builder, &uq.query);
                        }
                    }
                    _ => {}
                }
            }
        }
        // Deprecated direct forms, still handled defensively. Results were
        // lowered above.
        Some(Type::UserQuery(uq)) => push_user_deduped(builder, &uq.query),
        Some(Type::ToolCallResult(_)) => {}
        // Hardcoded-prompt inputs: surface their user-visible text if present.
        Some(Type::CreateNewProject(p)) => push_user_deduped(builder, &p.query),
        Some(Type::CloneRepository(c)) => push_user_deduped(builder, &c.url),
        Some(Type::SummarizeConversation(s)) => {
            push_user_deduped(builder, "Summarize the conversation so far.");
            if !s.prompt.is_empty() {
                push_user_deduped(builder, &s.prompt);
            }
        }
        // Passive follow-up suggestions: the client fires this after a shell
        // command (or agent response) completes and expects a `suggest_prompt`
        // tool call it can render as a chip. Turn the trigger into a directive
        // user message so the model calls that tool.
        Some(Type::GeneratePassiveSuggestions(passive)) => {
            lower_passive_suggestion(passive, builder)
        }
        _ => {}
    }
}

/// Turn a passive-suggestion trigger into a directive user message. We push a
/// plain user turn (rather than anything tool-specific) because the tool itself
/// is already advertised via `ToolRegistry`; the model just needs the context
/// plus an instruction to respond *only* by calling `suggest_prompt`.
fn lower_passive_suggestion(
    passive: &api::request::input::GeneratePassiveSuggestions,
    builder: &mut Conversation,
) {
    use api::request::input::generate_passive_suggestions::Trigger;
    match &passive.trigger {
        Some(Trigger::ShellCommandCompleted(scc)) => {
            let Some(cmd) = &scc.executed_shell_command else {
                return;
            };
            let directive = format!(
                "The user just ran a shell command in their terminal:\n\n\
                 $ {command}\n\
                 (exit code: {exit_code})\n\
                 {output}\n\n\
                 Suggest ONE helpful follow-up command by calling the `suggest_prompt` tool. \
                 If the command failed, suggest the corrected command. Keep the `label` short \
                 (2-4 words). Do NOT reply with prose — only call the tool. If nothing useful \
                 applies, do not call the tool.",
                command = cmd.command,
                exit_code = cmd.exit_code,
                output = cmd.output,
            );
            push_user_deduped(builder, &directive);
        }
        Some(Trigger::AgentResponseCompleted(_)) => {
            push_user_deduped(
                builder,
                "The agent just finished responding. Suggest ONE helpful next step by calling \
                 the `suggest_prompt` tool. Keep the `label` short. Do NOT reply with prose — \
                 only call the tool. If nothing useful applies, do not call the tool.",
            );
        }
        // The `FilesChanged` / `CommandRun` triggers are deprecated placeholders
        // (empty payloads); nothing actionable to prompt on.
        _ => {}
    }
}

/// Fold user-attached context (pinned terminal blocks, selected text, files)
/// from `input.context` into the current user turn. Environment context
/// (directory/git/OS/project rules) is intentionally skipped — that belongs in
/// the system prompt (see `system_prompt.rs`), not the message stream.
fn lower_attached_context(ctx: &api::InputContext, builder: &mut Conversation) {
    for cmd in &ctx.executed_shell_commands {
        if cmd.command.is_empty() && cmd.output.is_empty() {
            continue;
        }
        let mut block = format!("[Attached terminal block]\n$ {}", cmd.command);
        if !cmd.output.is_empty() {
            block.push('\n');
            block.push_str(&cmd.output);
        }
        push_user_deduped(builder, &block);
    }
    for selected in &ctx.selected_text {
        if !selected.text.is_empty() {
            push_user_deduped(builder, &format!("[Attached selection]\n{}", selected.text));
        }
    }
    for file in &ctx.files {
        if let Some(content) = &file.content
            && !content.content.is_empty()
        {
            push_user_deduped(
                builder,
                &format!(
                    "[Attached file: {}]\n{}",
                    content.file_path, content.content
                ),
            );
        }
    }
}

fn push_input_result(
    builder: &mut Conversation,
    tr: &api::request::input::ToolCallResult,
    seen_result_ids: &mut HashSet<String>,
    new_tool_results: &mut Vec<api::request::input::ToolCallResult>,
) {
    let result = decode_input_result(tr);
    if seen_result_ids.contains(&result.id) {
        return;
    }
    seen_result_ids.insert(result.id.clone());
    builder.push_tool_result(result);
    new_tool_results.push(tr.clone());
}

/// Push a user message unless it exactly duplicates the last user message
/// already present (the just-typed query can appear in both task and input).
fn push_user_deduped(builder: &mut Conversation, text: &str) {
    if text.is_empty() {
        return;
    }
    if let Some(NeutralMsg::User(last)) = builder.messages.last()
        && last == text
    {
        return;
    }
    builder.push_user(text.to_string());
}

pub fn new_id() -> String {
    uuid::Uuid::new_v4().to_string()
}
