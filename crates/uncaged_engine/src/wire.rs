//! Build the `ResponseEvent`s Warp's client consumes.
//!
//! The client renders Agent Mode by applying a stream of events: one
//! `StreamInit`, then `ClientActions` that create a task / add messages /
//! append streaming text / emit tool calls, then one `StreamFinished`. These
//! helpers construct those events; the engine sequences them.

use crate::proto::api;

/// The agent-output field path used by `AppendToMessageContent` to stream text
/// deltas into an existing message.
const AGENT_OUTPUT_TEXT_PATH: &str = "agent_output.text";

pub fn init_event(conversation_id: &str, request_id: &str, run_id: &str) -> api::ResponseEvent {
    api::ResponseEvent {
        r#type: Some(api::response_event::Type::Init(
            api::response_event::StreamInit {
                conversation_id: conversation_id.to_string(),
                request_id: request_id.to_string(),
                run_id: run_id.to_string(),
            },
        )),
    }
}

/// Wrap one or more client actions into a single event.
pub fn client_actions(actions: Vec<api::ClientAction>) -> api::ResponseEvent {
    api::ResponseEvent {
        r#type: Some(api::response_event::Type::ClientActions(
            api::response_event::ClientActions { actions },
        )),
    }
}

pub fn finished_done() -> api::ResponseEvent {
    api::ResponseEvent {
        r#type: Some(api::response_event::Type::Finished(
            api::response_event::StreamFinished {
                reason: Some(api::response_event::stream_finished::Reason::Done(
                    api::response_event::stream_finished::Done {},
                )),
                ..Default::default()
            },
        )),
    }
}

pub fn finished_error(message: impl Into<String>) -> api::ResponseEvent {
    api::ResponseEvent {
        r#type: Some(api::response_event::Type::Finished(
            api::response_event::StreamFinished {
                reason: Some(api::response_event::stream_finished::Reason::InternalError(
                    api::response_event::stream_finished::InternalError {
                        message: message.into(),
                    },
                )),
                ..Default::default()
            },
        )),
    }
}

/// `CreateTask` for conversations that don't have a task yet.
pub fn create_task(task_id: &str) -> api::ClientAction {
    api::ClientAction {
        action: Some(api::client_action::Action::CreateTask(
            api::client_action::CreateTask {
                task: Some(api::Task {
                    id: task_id.to_string(),
                    ..Default::default()
                }),
            },
        )),
    }
}

/// `CreateTask` for a subtask of `parent_task_id`. The client ties it to the
/// subagent tool call in the parent that names it, so add that call first.
pub fn create_subtask(task_id: &str, parent_task_id: &str) -> api::ClientAction {
    api::ClientAction {
        action: Some(api::client_action::Action::CreateTask(
            api::client_action::CreateTask {
                task: Some(api::Task {
                    id: task_id.to_string(),
                    dependencies: Some(api::task::Dependencies {
                        parent_task_id: parent_task_id.to_string(),
                    }),
                    ..Default::default()
                }),
            },
        )),
    }
}

/// The tool call that hands a running command to a CLI subagent (subtask
/// `task_id`). The client shows that subtask's tool calls on the command's
/// block, where the user can approve them or take over. `payload` is what the
/// subagent starts from (the client doesn't show it).
pub fn cli_subagent_call_message(
    message_id: &str,
    tool_call_id: &str,
    task_id: &str,
    command_id: &str,
    payload: &str,
) -> api::Message {
    use api::message::tool_call::subagent;
    tool_call_message(
        message_id,
        tool_call_id,
        api::message::tool_call::Tool::Subagent(api::message::tool_call::Subagent {
            task_id: task_id.to_string(),
            payload: payload.to_string(),
            metadata: Some(subagent::Metadata::Cli(subagent::CliSubagent {
                command_id: command_id.to_string(),
            })),
        }),
    )
}

/// The result that ends a subagent call. Once it's in the parent task, the
/// client stops sending the subtask.
pub fn subagent_result_message(
    message_id: &str,
    tool_call_id: &str,
    payload: &str,
) -> api::Message {
    api::Message {
        id: message_id.to_string(),
        message: Some(api::message::Message::ToolCallResult(
            api::message::ToolCallResult {
                tool_call_id: tool_call_id.to_string(),
                result: Some(api::message::tool_call_result::Result::Subagent(
                    api::message::tool_call_result::SubagentResult {
                        payload: payload.to_string(),
                    },
                )),
                ..Default::default()
            },
        )),
        ..Default::default()
    }
}

/// A message the user sent. The client sends it only with the request it
/// starts, so the engine records it in the task for later requests to replay.
pub fn user_query_message(message_id: &str, query: api::message::UserQuery) -> api::Message {
    api::Message {
        id: message_id.to_string(),
        message: Some(api::message::Message::UserQuery(query)),
        ..Default::default()
    }
}

/// `AddMessagesToTask` — seed a new message in the task.
pub fn add_message(task_id: &str, message: api::Message) -> api::ClientAction {
    api::ClientAction {
        action: Some(api::client_action::Action::AddMessagesToTask(
            api::client_action::AddMessagesToTask {
                task_id: task_id.to_string(),
                messages: vec![message],
            },
        )),
    }
}

/// `AppendToMessageContent` — stream a text delta into an existing agent message.
pub fn append_text(task_id: &str, message_id: &str, delta: &str) -> api::ClientAction {
    api::ClientAction {
        action: Some(api::client_action::Action::AppendToMessageContent(
            api::client_action::AppendToMessageContent {
                task_id: task_id.to_string(),
                message: Some(agent_text_message(message_id, delta)),
                mask: Some(prost_types::FieldMask {
                    paths: vec![AGENT_OUTPUT_TEXT_PATH.to_string()],
                }),
            },
        )),
    }
}

/// An agent-output (prose) message.
pub fn agent_text_message(message_id: &str, text: &str) -> api::Message {
    api::Message {
        id: message_id.to_string(),
        message: Some(api::message::Message::AgentOutput(
            api::message::AgentOutput {
                text: text.to_string(),
            },
        )),
        ..Default::default()
    }
}

/// A tool-call message the client will execute natively.
pub fn tool_call_message(
    message_id: &str,
    tool_call_id: &str,
    tool: api::message::tool_call::Tool,
) -> api::Message {
    api::Message {
        id: message_id.to_string(),
        message: Some(api::message::Message::ToolCall(api::message::ToolCall {
            tool_call_id: tool_call_id.to_string(),
            tool: Some(tool),
        })),
        ..Default::default()
    }
}

/// A tool-call result, as a task message. The client keeps a tool call's
/// result in its history only when the server adds it to the task (as Warp's
/// own server does); without it, later requests replay the call with no
/// result, which OpenAI-compatible and Anthropic backends reject.
pub fn tool_call_result_message(
    message_id: &str,
    result: &api::request::input::ToolCallResult,
) -> api::Message {
    api::Message {
        id: message_id.to_string(),
        message: Some(api::message::Message::ToolCallResult(
            api::message::ToolCallResult {
                tool_call_id: result.tool_call_id.clone(),
                result: result.result.as_ref().map(history_result),
                ..Default::default()
            },
        )),
        ..Default::default()
    }
}

/// The same result in the history message's type: both oneofs wrap the same
/// result messages, under (almost) the same variant names.
// `FileGlob` is deprecated in favour of `FileGlobV2`, but is still carried over.
#[allow(deprecated)]
fn history_result(
    result: &api::request::input::tool_call_result::Result,
) -> api::message::tool_call_result::Result {
    use api::message::tool_call_result::Result as Out;
    use api::request::input::tool_call_result::Result as In;
    match result {
        In::RunShellCommand(r) => Out::RunShellCommand(r.clone()),
        In::ReadFiles(r) => Out::ReadFiles(r.clone()),
        In::SearchCodebase(r) => Out::SearchCodebase(r.clone()),
        In::ApplyFileDiffs(r) => Out::ApplyFileDiffs(r.clone()),
        In::SuggestPlan(r) => Out::SuggestPlan(r.clone()),
        In::SuggestCreatePlan(r) => Out::SuggestCreatePlan(*r),
        In::Grep(r) => Out::Grep(r.clone()),
        In::FileGlob(r) => Out::FileGlob(r.clone()),
        In::ReadMcpResource(r) => Out::ReadMcpResource(r.clone()),
        In::CallMcpTool(r) => Out::CallMcpTool(r.clone()),
        In::WriteToLongRunningShellCommand(r) => Out::WriteToLongRunningShellCommand(r.clone()),
        In::SuggestNewConversation(r) => Out::SuggestNewConversation(r.clone()),
        In::FileGlobV2(r) => Out::FileGlobV2(r.clone()),
        In::SuggestPrompt(r) => Out::SuggestPrompt(*r),
        In::OpenCodeReview(r) => Out::OpenCodeReview(*r),
        In::InitProject(r) => Out::InitProject(*r),
        In::ReadDocuments(r) => Out::ReadDocuments(r.clone()),
        In::EditDocuments(r) => Out::EditDocuments(r.clone()),
        In::CreateDocuments(r) => Out::CreateDocuments(r.clone()),
        In::ReadShellCommandOutput(r) => Out::ReadShellCommandOutput(r.clone()),
        In::UseComputer(r) => Out::UseComputer(r.clone()),
        In::InsertReviewComments(r) => Out::InsertReviewComments(r.clone()),
        In::RequestComputerUse(r) => Out::RequestComputerUseResult(r.clone()),
        In::ReadSkill(r) => Out::ReadSkill(r.clone()),
        In::FetchConversation(r) => Out::FetchConversation(r.clone()),
        In::StartAgent(r) => Out::StartAgent(r.clone()),
        In::SendMessageToAgent(r) => Out::SendMessageToAgent(r.clone()),
        In::TransferShellCommandControlToUser(r) => {
            Out::TransferShellCommandControlToUser(r.clone())
        }
        In::AskUserQuestion(r) => Out::AskUserQuestion(r.clone()),
        In::StartAgentV2(r) => Out::StartAgentV2(r.clone()),
        In::UploadFileArtifact(r) => Out::UploadFileArtifact(r.clone()),
        In::RunAgentsResult(r) => Out::RunAgentsResult(r.clone()),
        In::WaitForEvents(r) => Out::WaitForEvents(*r),
    }
}
