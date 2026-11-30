//! Behavioral tests for the Uncaged engine. These run against the real
//! generated `warp_multi_agent_api` types, so they validate both the protocol
//! mapping and the conversation logic.

use serde_json::json;

use crate::config::ProviderConfig;
use crate::config::UncagedConfig;
use crate::model::NeutralMsg;
use crate::proto::api;
use crate::request_parse;
use crate::tools::ToolRegistry;
use crate::tools::decode_history_result;
use crate::wire;

// ---- config round-trips (must match what script/uncaged-setup writes) ----

#[test]
fn config_openai_compatible_round_trips() {
    let raw = r#"{
        "enabled": true,
        "provider": {
            "kind": "openai_compatible",
            "base_url": "http://localhost:11434/v1",
            "model": "llama3.1:8b",
            "max_tokens": 8192,
            "label": "ollama"
        }
    }"#;
    let cfg: UncagedConfig = serde_json::from_str(raw).unwrap();
    assert!(cfg.enabled);
    match cfg.provider {
        ProviderConfig::OpenAiCompatible {
            model, base_url, ..
        } => {
            assert_eq!(model, "llama3.1:8b");
            assert_eq!(base_url, "http://localhost:11434/v1");
        }
        other => panic!("wrong variant: {other:?}"),
    }
}

#[test]
fn config_anthropic_round_trips() {
    let raw = r#"{"enabled":true,"provider":{"kind":"anthropic","api_key":"sk-ant-x","model":"claude-sonnet-4-5"}}"#;
    let cfg: UncagedConfig = serde_json::from_str(raw).unwrap();
    match cfg.provider {
        ProviderConfig::Anthropic {
            model,
            base_url,
            max_tokens,
            ..
        } => {
            assert_eq!(model, "claude-sonnet-4-5");
            // base_url + max_tokens come from serde defaults.
            assert_eq!(base_url, crate::config::ANTHROPIC_DEFAULT_BASE_URL);
            assert_eq!(max_tokens, 8192);
        }
        other => panic!("wrong variant: {other:?}"),
    }
}

#[test]
fn config_acp_round_trips() {
    let raw = r#"{"enabled":true,"provider":{"kind":"acp","command":["claude-code-acp"]}}"#;
    let cfg: UncagedConfig = serde_json::from_str(raw).unwrap();
    match cfg.provider {
        ProviderConfig::Acp { command, .. } => assert_eq!(command, vec!["claude-code-acp"]),
        other => panic!("wrong variant: {other:?}"),
    }
}

#[test]
fn config_serializes_with_expected_tag() {
    let cfg = UncagedConfig {
        enabled: true,
        provider: ProviderConfig::OpenAiCompatible {
            base_url: "http://localhost:1234/v1".into(),
            api_key: None,
            model: "x".into(),
            max_tokens: 8192,
            label: Some("lmstudio".into()),
        },
    };
    let json = serde_json::to_string(&cfg).unwrap();
    assert!(
        json.contains("\"kind\":\"openai_compatible\""),
        "tag mismatch: {json}"
    );
}

// ---- tool registry: schema, encode, decode ----

#[test]
fn registry_exposes_supported_builtins_only() {
    let request = api::Request {
        settings: Some(api::request::Settings {
            supported_tools: vec![api::ToolType::RunShellCommand as i32],
            ..Default::default()
        }),
        ..Default::default()
    };
    let registry = ToolRegistry::build(&request, false);
    let names: Vec<&str> = registry.specs.iter().map(|s| s.name.as_str()).collect();
    assert!(names.contains(&"run_shell_command"));
    assert!(
        !names.contains(&"grep"),
        "grep should not be offered when unsupported"
    );
}

#[test]
fn encode_run_shell_command() {
    let request = api::Request::default();
    let registry = ToolRegistry::build(&request, false);
    let tool = registry
        .encode("run_shell_command", &json!({ "command": "ls -la" }))
        .expect("should encode");
    match tool {
        api::message::tool_call::Tool::RunShellCommand(c) => assert_eq!(c.command, "ls -la"),
        other => panic!("wrong tool: {other:?}"),
    }
}

// ---- attached context (regression: pinned blocks must reach the model) ----

#[test]
fn attached_block_context_is_surfaced_to_the_model() {
    // A user pins a terminal block ("Attach as agent context") and asks a question.
    // The block rides on `input.context.executed_shell_commands`; the engine must
    // fold it into the user turn (it used to be silently dropped).
    let request = api::Request {
        input: Some(api::request::Input {
            context: Some(api::InputContext {
                executed_shell_commands: vec![api::ExecutedShellCommand {
                    command: "git stus".to_string(),
                    output: "git: 'stus' is not a git command.".to_string(),
                    ..Default::default()
                }],
                selected_text: vec![api::input_context::SelectedText {
                    text: "let x = broken;".to_string(),
                }],
                ..Default::default()
            }),
            // The context path runs independently of the query type; leaving this
            // `None` isolates the regression (attached context being dropped).
            r#type: None,
        }),
        ..Default::default()
    };

    let parsed = request_parse::parse(&request);
    let user_text = parsed
        .messages
        .iter()
        .filter_map(|m| match m {
            NeutralMsg::User(t) => Some(t.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n");

    assert!(
        user_text.contains("git stus"),
        "attached command missing:\n{user_text}"
    );
    assert!(
        user_text.contains("not a git command"),
        "attached output missing:\n{user_text}"
    );
    assert!(
        user_text.contains("let x = broken;"),
        "selected text missing:\n{user_text}"
    );
}

// ---- passive suggestions (chip after a shell command completes) ----

#[test]
fn passive_suggestion_request_prompts_for_a_tool_call() {
    // The client fires `GeneratePassiveSuggestions` after `git stat` fails. The
    // engine must (a) surface the command in a user turn that instructs the model
    // to call `suggest_prompt`, and (b) actually advertise that tool.
    use api::request::input::GeneratePassiveSuggestions;
    use api::request::input::generate_passive_suggestions as gps;

    let request = api::Request {
        input: Some(api::request::Input {
            r#type: Some(api::request::input::Type::GeneratePassiveSuggestions(
                GeneratePassiveSuggestions {
                    trigger: Some(gps::Trigger::ShellCommandCompleted(
                        gps::ShellCommandCompleted {
                            executed_shell_command: Some(api::ExecutedShellCommand {
                                command: "git stat".into(),
                                output: "git: 'stat' is not a git command.".into(),
                                exit_code: 1,
                                ..Default::default()
                            }),
                            ..Default::default()
                        },
                    )),
                    ..Default::default()
                },
            )),
            ..Default::default()
        }),
        settings: Some(api::request::Settings {
            supported_tools: vec![api::ToolType::SuggestPrompt as i32],
            ..Default::default()
        }),
        ..Default::default()
    };

    let parsed = request_parse::parse(&request);
    let user_text = parsed
        .messages
        .iter()
        .filter_map(|m| match m {
            NeutralMsg::User(t) => Some(t.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        user_text.contains("git stat"),
        "command missing:\n{user_text}"
    );
    assert!(
        user_text.contains("suggest_prompt"),
        "directive to call the tool missing:\n{user_text}"
    );

    // The tool must be offered, or the model has nothing to call.
    let registry = ToolRegistry::build(&request, false);
    let names: Vec<&str> = registry.specs.iter().map(|s| s.name.as_str()).collect();
    assert!(
        names.contains(&"suggest_prompt"),
        "suggest_prompt not advertised: {names:?}"
    );
}

#[test]
fn encode_apply_file_diffs() {
    let registry = ToolRegistry::build(&api::Request::default(), false);
    let tool = registry
        .encode(
            "apply_file_diffs",
            &json!({
                "summary": "tweak",
                "diffs": [{ "file_path": "a.rs", "search": "foo", "replace": "bar" }]
            }),
        )
        .expect("should encode");
    match tool {
        api::message::tool_call::Tool::ApplyFileDiffs(a) => {
            assert_eq!(a.summary, "tweak");
            assert_eq!(a.diffs.len(), 1);
            assert_eq!(a.diffs[0].file_path, "a.rs");
            assert_eq!(a.diffs[0].replace, "bar");
        }
        other => panic!("wrong tool: {other:?}"),
    }
}

#[test]
fn encode_unknown_tool_returns_none() {
    let registry = ToolRegistry::build(&api::Request::default(), false);
    assert!(
        registry
            .encode("definitely_not_a_tool", &json!({}))
            .is_none()
    );
}

#[test]
fn decode_shell_result_includes_output_and_exit() {
    let result = api::message::ToolCallResult {
        tool_call_id: "t1".into(),
        result: Some(api::message::tool_call_result::Result::RunShellCommand(
            api::RunShellCommandResult {
                command: "echo hi".into(),
                result: Some(api::run_shell_command_result::Result::CommandFinished(
                    api::ShellCommandFinished {
                        output: "hi".into(),
                        exit_code: 0,
                        ..Default::default()
                    },
                )),
                ..Default::default()
            },
        )),
        ..Default::default()
    };
    let decoded = decode_history_result(&result);
    assert_eq!(decoded.id, "t1");
    assert!(decoded.content.contains("hi"));
    assert!(decoded.content.contains("exit code 0"));
    assert!(!decoded.is_error);
}

#[test]
fn decode_shell_result_nonzero_exit_is_error() {
    let result = api::message::ToolCallResult {
        tool_call_id: "t2".into(),
        result: Some(api::message::tool_call_result::Result::RunShellCommand(
            api::RunShellCommandResult {
                command: "false".into(),
                result: Some(api::run_shell_command_result::Result::CommandFinished(
                    api::ShellCommandFinished {
                        output: String::new(),
                        exit_code: 1,
                        ..Default::default()
                    },
                )),
                ..Default::default()
            },
        )),
        ..Default::default()
    };
    assert!(decode_history_result(&result).is_error);
}

// ---- request parsing: coalescing + dedup ----

#[test]
fn parse_builds_coalesced_deduped_conversation() {
    // History: a user query, an agent reply, a tool call.
    let history_task = api::Task {
        id: "task-1".into(),
        messages: vec![
            message_with(api::message::Message::UserQuery(api::message::UserQuery {
                query: "list files".into(),
                ..Default::default()
            })),
            message_with(api::message::Message::AgentOutput(
                api::message::AgentOutput {
                    text: "Sure.".into(),
                },
            )),
            message_with(api::message::Message::ToolCall(api::message::ToolCall {
                tool_call_id: "tc-1".into(),
                tool: Some(api::message::tool_call::Tool::RunShellCommand(
                    api::message::tool_call::RunShellCommand {
                        command: "ls".into(),
                        ..Default::default()
                    },
                )),
                ..Default::default()
            })),
        ],
        ..Default::default()
    };

    // New input: the tool result the client just produced.
    let tool_result_input = api::request::input::user_inputs::UserInput {
        input: Some(
            api::request::input::user_inputs::user_input::Input::ToolCallResult(
                api::request::input::ToolCallResult {
                    tool_call_id: "tc-1".into(),
                    result: Some(
                        api::request::input::tool_call_result::Result::RunShellCommand(
                            api::RunShellCommandResult {
                                command: "ls".into(),
                                result: Some(
                                    api::run_shell_command_result::Result::CommandFinished(
                                        api::ShellCommandFinished {
                                            output: "a.txt".into(),
                                            exit_code: 0,
                                            ..Default::default()
                                        },
                                    ),
                                ),
                                ..Default::default()
                            },
                        ),
                    ),
                },
            ),
        ),
    };

    let request = api::Request {
        task_context: Some(api::request::TaskContext {
            tasks: vec![history_task],
            ..Default::default()
        }),
        input: Some(api::request::Input {
            r#type: Some(api::request::input::Type::UserInputs(
                api::request::input::UserInputs {
                    inputs: vec![tool_result_input],
                    ..Default::default()
                },
            )),
            ..Default::default()
        }),
        metadata: Some(api::request::Metadata {
            conversation_id: "conv-1".into(),
            ..Default::default()
        }),
        ..Default::default()
    };

    let parsed = request_parse::parse(&request);
    assert_eq!(parsed.conversation_id, "conv-1");
    assert_eq!(parsed.target_task_id.as_deref(), Some("task-1"));

    // Expect: User("list files"), Assistant{text+tool_use}, ToolResults[1].
    assert_eq!(parsed.messages.len(), 3);
    assert!(matches!(parsed.messages[0], NeutralMsg::User(ref t) if t == "list files"));
    match &parsed.messages[1] {
        NeutralMsg::Assistant { text, tool_uses } => {
            assert_eq!(text.as_deref(), Some("Sure."));
            assert_eq!(tool_uses.len(), 1);
            assert_eq!(tool_uses[0].id, "tc-1");
            assert_eq!(tool_uses[0].name, "run_shell_command");
        }
        other => panic!("expected assistant turn, got {other:?}"),
    }
    match &parsed.messages[2] {
        NeutralMsg::ToolResults(results) => {
            assert_eq!(results.len(), 1);
            assert_eq!(results[0].id, "tc-1");
            assert!(results[0].content.contains("a.txt"));
        }
        other => panic!("expected tool results, got {other:?}"),
    }
}

// ---- wire builders ----

#[test]
fn wire_init_and_finished_have_expected_variants() {
    let init = wire::init_event("c", "r", "run");
    assert!(matches!(
        init.r#type,
        Some(api::response_event::Type::Init(_))
    ));
    let finished = wire::finished_done();
    match finished.r#type {
        Some(api::response_event::Type::Finished(f)) => assert!(matches!(
            f.reason,
            Some(api::response_event::stream_finished::Reason::Done(_))
        )),
        _ => panic!("expected finished event"),
    }
}

#[test]
fn wire_append_text_targets_agent_output() {
    let action = wire::append_text("task-1", "msg-1", "hello");
    match action.action {
        Some(api::client_action::Action::AppendToMessageContent(append)) => {
            assert_eq!(append.task_id, "task-1");
            let mask = append.mask.expect("mask present");
            assert_eq!(mask.paths, vec!["agent_output.text".to_string()]);
        }
        other => panic!("wrong action: {other:?}"),
    }
}

fn message_with(message: api::message::Message) -> api::Message {
    api::Message {
        message: Some(message),
        ..Default::default()
    }
}

// ---- tool calls and their results (#43) ----

/// A history `ToolCall` message running `command`.
fn shell_call(id: &str, command: &str) -> api::Message {
    message_with(api::message::Message::ToolCall(api::message::ToolCall {
        tool_call_id: id.into(),
        tool: Some(api::message::tool_call::Tool::RunShellCommand(
            api::message::tool_call::RunShellCommand {
                command: command.into(),
                ..Default::default()
            },
        )),
    }))
}

fn user_query(text: &str) -> api::Message {
    message_with(api::message::Message::UserQuery(api::message::UserQuery {
        query: text.into(),
        ..Default::default()
    }))
}

fn agent_text(text: &str) -> api::Message {
    message_with(api::message::Message::AgentOutput(
        api::message::AgentOutput { text: text.into() },
    ))
}

/// A request continuing `history` with a new typed `query`.
fn follow_up_request(history: Vec<api::Message>, query: &str) -> api::Request {
    api::Request {
        task_context: Some(api::request::TaskContext {
            tasks: vec![api::Task {
                id: "task-1".into(),
                messages: history,
                ..Default::default()
            }],
        }),
        input: Some(api::request::Input {
            r#type: Some(api::request::input::Type::UserInputs(
                api::request::input::UserInputs {
                    inputs: vec![api::request::input::user_inputs::UserInput {
                        input: Some(
                            api::request::input::user_inputs::user_input::Input::UserQuery(
                                api::request::input::UserQuery {
                                    query: query.into(),
                                    ..Default::default()
                                },
                            ),
                        ),
                    }],
                },
            )),
            ..Default::default()
        }),
        ..Default::default()
    }
}

/// The rule OpenAI-compatible and Anthropic backends enforce: every tool call
/// is immediately followed by a result for it, and every result answers a tool
/// call in the assistant turn right before it.
fn assert_tool_calls_answered(messages: &[NeutralMsg]) {
    for (i, message) in messages.iter().enumerate() {
        match message {
            NeutralMsg::Assistant { tool_uses, .. } if !tool_uses.is_empty() => {
                let Some(NeutralMsg::ToolResults(results)) = messages.get(i + 1) else {
                    panic!("tool calls at {i} aren't followed by results: {messages:#?}");
                };
                for call in tool_uses {
                    assert!(
                        results.iter().any(|r| r.id == call.id),
                        "tool call {} has no result: {messages:#?}",
                        call.id
                    );
                }
            }
            NeutralMsg::ToolResults(results) => {
                let Some(NeutralMsg::Assistant { tool_uses, .. }) =
                    i.checked_sub(1).and_then(|p| messages.get(p))
                else {
                    panic!("tool results at {i} don't follow tool calls: {messages:#?}");
                };
                for result in results {
                    assert!(
                        tool_uses.iter().any(|c| c.id == result.id),
                        "result {} answers no tool call: {messages:#?}",
                        result.id
                    );
                }
            }
            _ => {}
        }
    }
}

#[test]
fn a_tool_call_whose_result_was_never_recorded_still_gets_one() {
    // The conversation from #43: an earlier round ran a shell command, but its
    // result never made it into the task, then the model replied and the user
    // asked something else.
    let request = follow_up_request(
        vec![
            user_query("list files"),
            shell_call("run_shell_command:1", "ls"),
            agent_text("There are two files."),
            user_query("now count the lines"),
        ],
        "now count the lines",
    );

    let parsed = request_parse::parse(&request);
    assert_tool_calls_answered(&parsed.messages);
}

/// The result of running `ls`, as the client sends it in `input`.
fn shell_result(id: &str, output: &str) -> api::request::input::ToolCallResult {
    api::request::input::ToolCallResult {
        tool_call_id: id.into(),
        result: Some(
            api::request::input::tool_call_result::Result::RunShellCommand(
                api::RunShellCommandResult {
                    command: "ls".into(),
                    result: Some(api::run_shell_command_result::Result::CommandFinished(
                        api::ShellCommandFinished {
                            output: output.into(),
                            exit_code: 0,
                            ..Default::default()
                        },
                    )),
                    ..Default::default()
                },
            ),
        ),
    }
}

/// A request sending `results` for tool calls in `history`.
fn tool_results_request(
    history: Vec<api::Message>,
    results: Vec<api::request::input::ToolCallResult>,
) -> api::Request {
    let inputs = results
        .into_iter()
        .map(|result| api::request::input::user_inputs::UserInput {
            input: Some(
                api::request::input::user_inputs::user_input::Input::ToolCallResult(result),
            ),
        })
        .collect();
    let mut request = follow_up_request(history, "");
    request.input = Some(api::request::Input {
        r#type: Some(api::request::input::Type::UserInputs(
            api::request::input::UserInputs { inputs },
        )),
        ..Default::default()
    });
    request
}

#[test]
fn a_missing_result_gets_a_placeholder_and_stray_results_are_dropped() {
    use crate::model::MISSING_TOOL_RESULT;
    use crate::model::ToolResult;
    use crate::model::ToolUse;
    use crate::model::answer_tool_calls;

    let call = |id: &str| ToolUse {
        id: id.into(),
        name: "run_shell_command".into(),
        input: json!({}),
    };
    let result = |id: &str| ToolResult {
        id: id.into(),
        content: format!("output of {id}"),
        is_error: false,
    };
    let messages = answer_tool_calls(vec![
        NeutralMsg::User("go".into()),
        // Two calls; only the second has a result, plus one that answers
        // nothing.
        NeutralMsg::Assistant {
            text: None,
            tool_uses: vec![call("a"), call("b")],
        },
        NeutralMsg::ToolResults(vec![result("stray"), result("b")]),
        // A result with no tool call before it at all.
        NeutralMsg::ToolResults(vec![result("orphan")]),
        NeutralMsg::User("next".into()),
    ]);
    assert_tool_calls_answered(&messages);
    assert_eq!(messages.len(), 4);
    let NeutralMsg::ToolResults(results) = &messages[2] else {
        panic!("expected tool results: {messages:#?}");
    };
    // In call order: a placeholder for `a`, then `b`'s real result.
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].id, "a");
    assert_eq!(results[0].content, MISSING_TOOL_RESULT);
    assert!(results[0].is_error);
    assert_eq!(results[1].id, "b");
    assert_eq!(results[1].content, "output of b");
}

#[test]
fn a_new_tool_result_is_reported_for_recording_once() {
    let history = vec![user_query("list files"), shell_call("tc-1", "ls")];

    // Fresh from the client: not in the history yet, so it's reported.
    let parsed = request_parse::parse(&tool_results_request(
        history.clone(),
        vec![shell_result("tc-1", "a.txt")],
    ));
    assert_eq!(parsed.new_tool_results.len(), 1);
    assert_eq!(parsed.new_tool_results[0].tool_call_id, "tc-1");

    // Already in the history (recorded by an earlier turn): not reported again.
    let mut recorded = history;
    recorded.push(wire::tool_call_result_message(
        "m-1",
        &shell_result("tc-1", "a.txt"),
    ));
    let parsed = request_parse::parse(&tool_results_request(
        recorded,
        vec![shell_result("tc-1", "a.txt")],
    ));
    assert!(parsed.new_tool_results.is_empty());
    assert_tool_calls_answered(&parsed.messages);
}

#[test]
fn a_recorded_tool_result_reads_back_the_same() {
    let input = shell_result("tc-1", "a.txt");
    let message = wire::tool_call_result_message("m-1", &input);
    let Some(api::message::Message::ToolCallResult(recorded)) = &message.message else {
        panic!("expected a tool call result message: {message:?}");
    };
    let read_back = decode_history_result(recorded);
    let original = crate::tools::decode_input_result(&input);
    assert_eq!(message.id, "m-1");
    assert_eq!(read_back.id, original.id);
    assert_eq!(read_back.content, original.content);
    assert_eq!(read_back.is_error, original.is_error);
}

/// A provider that streams `reply` and keeps what it was sent.
struct FakeProvider {
    sent: std::sync::Arc<std::sync::Mutex<Option<crate::model::Conversation>>>,
    reply: Vec<crate::providers::ProviderEvent>,
}

impl crate::providers::Provider for FakeProvider {
    fn stream(
        &self,
        conversation: crate::model::Conversation,
    ) -> futures::stream::BoxStream<'static, crate::providers::ProviderEvent> {
        use futures::StreamExt as _;
        *self.sent.lock().unwrap() = Some(conversation);
        futures::stream::iter(self.reply.clone()).boxed()
    }
}

/// A model reply of just "Done.".
fn says_done() -> Vec<crate::providers::ProviderEvent> {
    vec![
        crate::providers::ProviderEvent::TextDelta("Done.".into()),
        crate::providers::ProviderEvent::Done,
    ]
}

/// Run one turn of `request` against a [`FakeProvider`] that streams `reply`:
/// the client actions the engine sent, in order, and the conversation the
/// provider got.
async fn run_fake_turn(
    request: &api::Request,
    reply: Vec<crate::providers::ProviderEvent>,
) -> (Vec<api::client_action::Action>, crate::model::Conversation) {
    use futures::StreamExt as _;
    let sent = std::sync::Arc::new(std::sync::Mutex::new(None));
    let provider = FakeProvider {
        sent: sent.clone(),
        reply,
    };
    let events: Vec<_> = crate::engine::run_turn_with(request, |_| Box::new(provider))
        .collect()
        .await;
    let actions = events
        .into_iter()
        .filter_map(|event| match event.unwrap().r#type {
            Some(api::response_event::Type::ClientActions(actions)) => Some(actions.actions),
            _ => None,
        })
        .flatten()
        .filter_map(|action| action.action)
        .collect();
    let conversation = sent
        .lock()
        .unwrap()
        .take()
        .expect("the provider was called");
    (actions, conversation)
}

#[tokio::test]
async fn a_turn_records_its_tool_results_before_the_reply() {
    let history = vec![user_query("list files"), shell_call("tc-1", "ls")];
    let request = tool_results_request(history.clone(), vec![shell_result("tc-1", "a.txt")]);

    let (actions, conversation) = run_fake_turn(&request, says_done()).await;
    assert_tool_calls_answered(&conversation.messages);

    // The result is added to the task first, then the reply.
    let added: Vec<_> = actions
        .iter()
        .filter_map(|action| match action {
            api::client_action::Action::AddMessagesToTask(add) => Some(add),
            _ => None,
        })
        .collect();
    assert_eq!(added.len(), 2, "{actions:#?}");
    assert_eq!(added[0].task_id, "task-1");
    let recorded = &added[0].messages[0];
    let Some(api::message::Message::ToolCallResult(result)) = &recorded.message else {
        panic!("expected the tool result first: {actions:#?}");
    };
    assert_eq!(result.tool_call_id, "tc-1");
    assert!(matches!(
        added[1].messages[0].message,
        Some(api::message::Message::AgentOutput(_))
    ));

    // The client applies those actions to the task; the next request then
    // replays the call with its real result, not a placeholder.
    let mut next = history;
    next.push(recorded.clone());
    next.push(added[1].messages[0].clone());
    next.push(user_query("now count them"));
    let (_, conversation) =
        run_fake_turn(&follow_up_request(next, "now count them"), says_done()).await;
    assert_tool_calls_answered(&conversation.messages);
    let results: Vec<_> = conversation
        .messages
        .iter()
        .filter_map(|m| match m {
            NeutralMsg::ToolResults(results) => Some(results),
            _ => None,
        })
        .flatten()
        .collect();
    assert_eq!(results.len(), 1);
    assert!(results[0].content.contains("a.txt"), "{results:#?}");
}

/// The output of every tool result the provider was sent.
fn result_contents(conversation: &crate::model::Conversation) -> Vec<&str> {
    conversation
        .messages
        .iter()
        .filter_map(|m| match m {
            NeutralMsg::ToolResults(results) => Some(results),
            NeutralMsg::User(_) | NeutralMsg::Assistant { .. } => None,
        })
        .flatten()
        .map(|r| r.content.as_str())
        .collect()
}

#[tokio::test]
async fn a_reused_tool_call_id_is_replaced_so_both_results_survive() {
    use crate::providers::ProviderEvent;

    // Round 1 ran `run_shell_command:1` and recorded its result.
    let mut history = vec![
        user_query("list files"),
        shell_call("run_shell_command:1", "ls"),
        wire::tool_call_result_message("m-1", &shell_result("run_shell_command:1", "a.txt")),
        agent_text("There is one file."),
    ];

    // Round 2: a backend that numbers calls per response reuses that id, next
    // to a call with a fresh one.
    let reply = vec![
        ProviderEvent::ToolCall {
            id: "run_shell_command:1".into(),
            name: "run_shell_command".into(),
            input: json!({ "command": "ls -a" }),
        },
        ProviderEvent::ToolCall {
            id: "call-fresh".into(),
            name: "run_shell_command".into(),
            input: json!({ "command": "pwd" }),
        },
        ProviderEvent::Done,
    ];
    let (actions, _) = run_fake_turn(
        &follow_up_request(history.clone(), "and hidden ones?"),
        reply,
    )
    .await;
    let calls: Vec<_> = actions
        .iter()
        .filter_map(|action| match action {
            api::client_action::Action::AddMessagesToTask(add) => Some(add.messages.clone()),
            _ => None,
        })
        .flatten()
        .filter(|m| matches!(m.message, Some(api::message::Message::ToolCall(_))))
        .collect();
    let ids: Vec<_> = calls
        .iter()
        .map(|m| match &m.message {
            Some(api::message::Message::ToolCall(tc)) => tc.tool_call_id.clone(),
            other => panic!("expected a tool call: {other:?}"),
        })
        .collect();
    assert_eq!(ids.len(), 2, "{actions:#?}");
    assert!(!ids[0].is_empty());
    assert_ne!(
        ids[0], "run_shell_command:1",
        "a reused id must be replaced"
    );
    assert_eq!(ids[1], "call-fresh", "an unused id is kept");

    // The client runs the calls and sends their results under the new ids.
    history.push(user_query("and hidden ones?"));
    history.extend(calls);
    let request = tool_results_request(
        history,
        vec![
            shell_result(&ids[0], ".hidden"),
            shell_result(&ids[1], "/home"),
        ],
    );
    let parsed = request_parse::parse(&request);
    assert_eq!(
        parsed.new_tool_results.len(),
        2,
        "both results are recorded"
    );

    let (_, conversation) = run_fake_turn(&request, says_done()).await;
    assert_tool_calls_answered(&conversation.messages);
    let contents = result_contents(&conversation);
    assert_eq!(contents.len(), 3, "{contents:#?}");
    assert!(contents[0].contains("a.txt"), "{contents:#?}");
    assert!(contents[1].contains(".hidden"), "{contents:#?}");
    assert!(contents[2].contains("/home"), "{contents:#?}");
}

#[tokio::test]
async fn a_result_sent_with_an_attachment_stays_with_its_call() {
    // The user types a query with a selection attached while a tool result is
    // pending; the client sends the result and the query together.
    let history = vec![user_query("list files"), shell_call("tc-1", "ls")];
    let mut request = tool_results_request(history, vec![shell_result("tc-1", "a.txt")]);
    let input = request.input.as_mut().unwrap();
    input.context = Some(api::InputContext {
        selected_text: vec![api::input_context::SelectedText {
            text: "notes.md".into(),
        }],
        ..Default::default()
    });
    let Some(api::request::input::Type::UserInputs(inputs)) = &mut input.r#type else {
        panic!("expected user inputs");
    };
    inputs
        .inputs
        .push(api::request::input::user_inputs::UserInput {
            input: Some(
                api::request::input::user_inputs::user_input::Input::UserQuery(
                    api::request::input::UserQuery {
                        query: "which of these is newer?".into(),
                        ..Default::default()
                    },
                ),
            ),
        });

    let (_, conversation) = run_fake_turn(&request, says_done()).await;
    assert_tool_calls_answered(&conversation.messages);
    let contents = result_contents(&conversation);
    assert_eq!(contents.len(), 1, "{contents:#?}");
    assert!(
        contents[0].contains("a.txt"),
        "the real result is kept: {contents:#?}"
    );
    let Some(NeutralMsg::User(last)) = conversation.messages.last() else {
        panic!("expected the user turn last: {:#?}", conversation.messages);
    };
    assert!(last.contains("notes.md"), "{last}");
    assert!(last.contains("which of these is newer?"), "{last}");
}

// ---- long-running commands (#50) ----

/// What the client reports when it stops waiting for `du` while it still runs.
fn still_running(id: &str) -> api::request::input::ToolCallResult {
    api::request::input::ToolCallResult {
        tool_call_id: id.into(),
        result: Some(
            api::request::input::tool_call_result::Result::RunShellCommand(
                api::RunShellCommandResult {
                    command: "du -sh .".into(),
                    result: Some(
                        api::run_shell_command_result::Result::LongRunningCommandSnapshot(
                            api::LongRunningShellCommandSnapshot {
                                output: "12G\t./Library<|cursor|>".into(),
                                cursor: "<|cursor|>".into(),
                                command_id: "block-7".into(),
                                ..Default::default()
                            },
                        ),
                    ),
                    ..Default::default()
                },
            ),
        ),
    }
}

#[test]
fn a_still_running_command_shows_its_output_and_how_to_follow_up() {
    let result = crate::tools::decode_input_result(&still_running("tc-1"));
    assert!(!result.is_error);
    // The output as the client sent it, with its cursor marker explained.
    assert!(
        result.content.contains("12G\t./Library<|cursor|>"),
        "{}",
        result.content
    );
    assert!(
        result.content.contains("<|cursor|> marks the cursor"),
        "{}",
        result.content
    );
    assert!(result.content.contains("block-7"), "{}", result.content);
    assert!(
        result.content.contains("read_shell_command_output"),
        "{}",
        result.content
    );
}

#[test]
fn read_shell_command_output_waits_for_completion_unless_told_otherwise() {
    use api::message::tool_call::Tool;
    use api::message::tool_call::read_shell_command_output::Delay;

    let registry = ToolRegistry::build(&api::Request::default(), false);
    let names: Vec<_> = registry.specs.iter().map(|s| s.name.as_str()).collect();
    assert!(names.contains(&"read_shell_command_output"));
    assert!(names.contains(&"write_to_long_running_shell_command"));

    let encode = |input| match registry.encode("read_shell_command_output", &input) {
        Some(Tool::ReadShellCommandOutput(read)) => read,
        other => panic!("wrong tool: {other:?}"),
    };
    let wait = encode(json!({ "command_id": "block-7" }));
    assert_eq!(wait.command_id, "block-7");
    assert_eq!(wait.delay, Some(Delay::OnCompletion(())));
    let seconds =
        |wait| match encode(json!({ "command_id": "block-7", "wait_seconds": wait })).delay {
            Some(Delay::Duration(duration)) => duration.seconds,
            other => panic!("expected a duration: {other:?}"),
        };
    assert_eq!(seconds(json!(5)), 5);
    assert_eq!(seconds(json!(5.0)), 5);
    assert_eq!(seconds(json!(-3)), 0);
    assert_eq!(seconds(json!(500)), 120, "the client's cap");
    let not_a_number = json!({ "command_id": "block-7", "wait_seconds": "soon" });
    assert!(
        registry
            .encode("read_shell_command_output", &not_a_number)
            .is_none()
    );
    let peek = encode(json!({ "command_id": "block-7", "wait_seconds": 5 }));

    // Replayed from history as the same call.
    let call = api::message::ToolCall {
        tool_call_id: "tc-2".into(),
        tool: Some(Tool::ReadShellCommandOutput(peek)),
    };
    let replayed = crate::tools::decode_tool_call(&call);
    assert_eq!(replayed.name, "read_shell_command_output");
    assert_eq!(
        replayed.input,
        json!({ "command_id": "block-7", "wait_seconds": 5 })
    );

    // A read with no delay waits the client's default two seconds.
    let call = api::message::ToolCall {
        tool_call_id: "tc-2".into(),
        tool: Some(Tool::ReadShellCommandOutput(
            api::message::tool_call::ReadShellCommandOutput {
                command_id: "block-7".into(),
                delay: None,
            },
        )),
    };
    assert_eq!(
        crate::tools::decode_tool_call(&call).input,
        json!({ "command_id": "block-7", "wait_seconds": 2 })
    );
}

#[test]
fn write_to_long_running_shell_command_sends_keys() {
    use api::message::tool_call::Tool;
    use api::message::tool_call::write_to_long_running_shell_command::mode::Mode as M;

    let registry = ToolRegistry::build(&api::Request::default(), false);
    let encode = |input| match registry.encode("write_to_long_running_shell_command", &input) {
        Some(Tool::WriteToLongRunningShellCommand(write)) => write,
        other => panic!("wrong tool: {other:?}"),
    };
    // A line is the text plus Enter, with nothing in front of it.
    let answer = encode(json!({ "command_id": "block-7", "input": "y" }));
    assert_eq!(answer.input, b"y\r");
    assert_eq!(answer.mode.and_then(|m| m.mode), Some(M::Raw(())));
    let enter = encode(json!({ "command_id": "block-7", "input": "", "mode": "line" }));
    assert_eq!(enter.input, b"\r");
    let interrupt = encode(json!({ "command_id": "block-7", "input": "\u{3}", "mode": "raw" }));
    assert_eq!(interrupt.input, [3]);
    assert_eq!(interrupt.mode.and_then(|m| m.mode), Some(M::Raw(())));

    // A malformed call writes nothing.
    for input in [
        json!({ "command_id": "block-7" }),
        json!({ "command_id": "block-7", "input": 42 }),
        json!({ "command_id": "block-7", "input": "y", "mode": "block" }),
        json!({ "command_id": "block-7", "input": "y", "mode": "typo" }),
    ] {
        assert!(
            registry
                .encode("write_to_long_running_shell_command", &input)
                .is_none(),
            "{input}"
        );
    }

    let call = api::message::ToolCall {
        tool_call_id: "tc-3".into(),
        tool: Some(Tool::WriteToLongRunningShellCommand(interrupt)),
    };
    let replayed = crate::tools::decode_tool_call(&call);
    assert_eq!(replayed.name, "write_to_long_running_shell_command");
    assert_eq!(
        replayed.input,
        json!({ "command_id": "block-7", "input": "\u{3}", "mode": "raw" })
    );
}

#[test]
fn following_up_on_a_command_reads_back_as_text() {
    use api::request::input::tool_call_result::Result as R;

    let finished = crate::tools::decode_input_result(&api::request::input::ToolCallResult {
        tool_call_id: "tc-2".into(),
        result: Some(R::ReadShellCommandOutput(
            api::ReadShellCommandOutputResult {
                command: "du -sh .".into(),
                result: Some(
                    api::read_shell_command_output_result::Result::CommandFinished(
                        api::ShellCommandFinished {
                            output: "45G\t.".into(),
                            exit_code: 0,
                            ..Default::default()
                        },
                    ),
                ),
            },
        )),
    });
    assert!(!finished.is_error);
    assert!(
        finished.content.contains("$ du -sh ."),
        "{}",
        finished.content
    );
    assert!(finished.content.contains("45G"), "{}", finished.content);

    let gone = crate::tools::decode_input_result(&api::request::input::ToolCallResult {
        tool_call_id: "tc-3".into(),
        result: Some(R::WriteToLongRunningShellCommand(
            api::WriteToLongRunningShellCommandResult {
                result: Some(
                    api::write_to_long_running_shell_command_result::Result::Error(
                        api::ShellCommandError {
                            r#type: Some(api::shell_command_error::Type::CommandNotFound(())),
                        },
                    ),
                ),
            },
        )),
    });
    assert!(gone.is_error);
    assert!(gone.content.contains("command_id"), "{}", gone.content);
}

// ---- CLI subagents (#50) ----

/// Applies the engine's client actions to its tasks the way Warp's client
/// does, and sends what the client would with the next request: the root task
/// plus each subtask whose subagent call has no result yet.
struct FakeClient {
    tasks: Vec<api::Task>,
}

impl FakeClient {
    fn new(history: Vec<api::Message>) -> Self {
        Self {
            tasks: vec![api::Task {
                id: "task-1".into(),
                messages: history,
                ..Default::default()
            }],
        }
    }

    fn apply(&mut self, actions: Vec<api::client_action::Action>) {
        use api::client_action::Action;
        for action in actions {
            match action {
                Action::CreateTask(create) => self.tasks.push(create.task.unwrap()),
                Action::AddMessagesToTask(add) => {
                    self.task_mut(&add.task_id).messages.extend(add.messages)
                }
                Action::AppendToMessageContent(append) => {
                    let delta = append.message.unwrap();
                    let task = self.task_mut(&append.task_id);
                    let message = task.messages.iter_mut().find(|m| m.id == delta.id).unwrap();
                    if let (
                        Some(api::message::Message::AgentOutput(text)),
                        Some(api::message::Message::AgentOutput(more)),
                    ) = (&mut message.message, delta.message)
                    {
                        text.text.push_str(&more.text);
                    }
                }
                other => panic!("unexpected client action: {other:#?}"),
            }
        }
    }

    fn task_mut(&mut self, id: &str) -> &mut api::Task {
        self.tasks
            .iter_mut()
            .find(|task| task.id == id)
            .unwrap_or_else(|| panic!("no task {id}"))
    }

    fn task(&self, id: &str) -> &api::Task {
        self.tasks.iter().find(|task| task.id == id).unwrap()
    }

    /// The subagent calls in the root task, with whether each has a result.
    fn subagent_calls(&self) -> Vec<(&api::message::tool_call::Subagent, bool)> {
        let root = &self.tasks[0];
        root.messages
            .iter()
            .filter_map(|message| match &message.message {
                Some(api::message::Message::ToolCall(api::message::ToolCall {
                    tool_call_id,
                    tool: Some(api::message::tool_call::Tool::Subagent(subagent)),
                })) => {
                    let answered = root.messages.iter().any(|m| {
                        matches!(&m.message, Some(api::message::Message::ToolCallResult(r))
                            if r.tool_call_id == *tool_call_id)
                    });
                    Some((subagent, answered))
                }
                _ => None,
            })
            .collect()
    }

    /// `request` as the client would send it, with the tasks in progress.
    fn send(&self, mut request: api::Request) -> api::Request {
        let mut tasks = vec![self.tasks[0].clone()];
        for (subagent, answered) in self.subagent_calls() {
            if !answered {
                tasks.push(self.task(&subagent.task_id).clone());
            }
        }
        // The client sends them in no particular order.
        tasks.reverse();
        request.task_context = Some(api::request::TaskContext { tasks });
        request
    }

    /// Run one turn: send `request`, apply what comes back.
    async fn turn(
        &mut self,
        request: api::Request,
        reply: Vec<crate::providers::ProviderEvent>,
    ) -> crate::model::Conversation {
        let (actions, conversation) = run_fake_turn(&self.send(request), reply).await;
        assert_tool_calls_answered(&conversation.messages);
        self.apply(actions);
        conversation
    }

    /// The task a tool call is in.
    fn task_of_call(&self, tool_call_id: &str) -> &str {
        self.tasks
            .iter()
            .find(|task| {
                task.messages.iter().any(|m| {
                    matches!(&m.message, Some(api::message::Message::ToolCall(c))
                        if c.tool_call_id == tool_call_id)
                })
            })
            .map(|task| task.id.as_str())
            .unwrap_or_else(|| panic!("no call {tool_call_id}"))
    }

    /// Whether the root task ends with the agent's reply.
    fn reply_is_in_root(&self) -> bool {
        matches!(
            self.tasks[0]
                .messages
                .last()
                .and_then(|m| m.message.as_ref()),
            Some(api::message::Message::AgentOutput(_))
        )
    }
}

fn tool_call(id: &str, name: &str, input: serde_json::Value) -> crate::providers::ProviderEvent {
    crate::providers::ProviderEvent::ToolCall {
        id: id.into(),
        name: name.into(),
        input,
    }
}

fn then_done(event: crate::providers::ProviderEvent) -> Vec<crate::providers::ProviderEvent> {
    vec![event, crate::providers::ProviderEvent::Done]
}

fn read_finished(id: &str, output: &str) -> api::request::input::ToolCallResult {
    api::request::input::ToolCallResult {
        tool_call_id: id.into(),
        result: Some(
            api::request::input::tool_call_result::Result::ReadShellCommandOutput(
                api::ReadShellCommandOutputResult {
                    command: "du -sh .".into(),
                    result: Some(
                        api::read_shell_command_output_result::Result::CommandFinished(
                            api::ShellCommandFinished {
                                output: output.into(),
                                exit_code: 0,
                                command_id: "block-7".into(),
                                ..Default::default()
                            },
                        ),
                    ),
                },
            ),
        ),
    }
}

fn write_still_running(id: &str, output: &str) -> api::request::input::ToolCallResult {
    api::request::input::ToolCallResult {
        tool_call_id: id.into(),
        result: Some(
            api::request::input::tool_call_result::Result::WriteToLongRunningShellCommand(
                api::WriteToLongRunningShellCommandResult {
                    result: Some(
                        api::write_to_long_running_shell_command_result::Result::LongRunningCommandSnapshot(
                            api::LongRunningShellCommandSnapshot {
                                output: output.into(),
                                command_id: "block-7".into(),
                                ..Default::default()
                            },
                        ),
                    ),
                },
            ),
        ),
    }
}

#[tokio::test]
async fn the_agent_can_wait_for_a_slow_command_to_finish() {
    // `du` is still running when the client stops waiting.
    let history = vec![user_query("disk usage?"), shell_call("tc-1", "du -sh .")];
    let mut client = FakeClient::new(history.clone());
    let conversation = client
        .turn(
            tool_results_request(history.clone(), vec![still_running("tc-1")]),
            then_done(tool_call(
                "tc-2",
                "read_shell_command_output",
                json!({ "command_id": "block-7" }),
            )),
        )
        .await;
    assert!(result_contents(&conversation)[0].contains("block-7"));

    // The command goes to a CLI subagent, and the wait goes in its subtask.
    let subagents = client.subagent_calls();
    assert_eq!(subagents.len(), 1, "{:#?}", client.tasks);
    let (subagent, answered) = subagents[0];
    assert!(!answered);
    assert!(matches!(
        &subagent.metadata,
        Some(api::message::tool_call::subagent::Metadata::Cli(cli)) if cli.command_id == "block-7"
    ));
    let subtask_id = subagent.task_id.clone();
    let subtask = client.task(&subtask_id);
    assert_eq!(
        subtask.dependencies.as_ref().unwrap().parent_task_id,
        "task-1"
    );
    assert_eq!(client.task_of_call("tc-2"), subtask_id);

    // It finishes; the subagent ends with how it ended, and the reply goes to
    // the conversation.
    let conversation = client
        .turn(
            tool_results_request(vec![], vec![read_finished("tc-2", "45G\t.")]),
            says_done(),
        )
        .await;
    let contents = result_contents(&conversation);
    assert_eq!(contents.len(), 2, "{contents:#?}");
    assert!(contents[0].contains("still running"), "{contents:#?}");
    assert!(contents[1].contains("45G"), "{contents:#?}");
    assert!(
        client.subagent_calls()[0].1,
        "the subagent should have ended"
    );
    assert!(client.reply_is_in_root(), "{:#?}", client.tasks);

    // Later turns no longer get the subtask, but still see how the command ended.
    let conversation = client
        .turn(follow_up_request(vec![], "thanks"), says_done())
        .await;
    let contents = result_contents(&conversation);
    assert_eq!(contents.len(), 2, "{contents:#?}");
    assert!(contents[1].contains("45G"), "{contents:#?}");
}

#[tokio::test]
async fn the_agent_answers_a_prompt_through_a_cli_subagent() {
    let history = vec![
        user_query("reset the config"),
        shell_call("tc-1", "./setup.sh"),
    ];
    let mut client = FakeClient::new(history.clone());

    // The script waits at its prompt; the agent answers it.
    client
        .turn(
            tool_results_request(history, vec![still_running("tc-1")]),
            then_done(tool_call(
                "tc-2",
                "write_to_long_running_shell_command",
                json!({ "command_id": "block-7", "input": "y" }),
            )),
        )
        .await;
    let subtask_id = client.subagent_calls()[0].0.task_id.clone();
    assert_eq!(client.task_of_call("tc-2"), subtask_id);

    // Still running after the answer: the agent keeps following it in the
    // same subagent, and its result is recorded there.
    let conversation = client
        .turn(
            tool_results_request(vec![], vec![write_still_running("tc-2", "Resetting...")]),
            then_done(tool_call(
                "tc-3",
                "read_shell_command_output",
                json!({ "command_id": "block-7" }),
            )),
        )
        .await;
    assert!(
        result_contents(&conversation)
            .last()
            .unwrap()
            .contains("Resetting...")
    );
    assert_eq!(client.subagent_calls().len(), 1, "{:#?}", client.tasks);
    assert_eq!(client.task_of_call("tc-3"), subtask_id);
    assert!(client.task(&subtask_id).messages.iter().any(|m| matches!(
        &m.message,
        Some(api::message::Message::ToolCallResult(r)) if r.tool_call_id == "tc-2"
    )));
}

#[tokio::test]
async fn a_new_message_from_the_user_ends_the_subagent() {
    let history = vec![user_query("disk usage?"), shell_call("tc-1", "du -sh .")];
    let mut client = FakeClient::new(history.clone());
    client
        .turn(
            offering_transfer(tool_results_request(history, vec![still_running("tc-1")])),
            says_done(),
        )
        .await;
    assert!(!client.subagent_calls()[0].1);

    client
        .turn(follow_up_request(vec![], "never mind"), says_done())
        .await;
    assert!(
        client.subagent_calls()[0].1,
        "the subagent should have ended"
    );
    assert!(client.reply_is_in_root(), "{:#?}", client.tasks);

    // From then on, the model sees it stopped following the command.
    let conversation = client
        .turn(follow_up_request(vec![], "what next?"), says_done())
        .await;
    let contents = result_contents(&conversation);
    assert!(
        contents.last().unwrap().contains("Stopped following"),
        "{contents:#?}"
    );
}

/// The user's turns in the conversation the provider got.
fn user_turns(conversation: &crate::model::Conversation) -> Vec<&str> {
    conversation
        .messages
        .iter()
        .filter_map(|m| match m {
            NeutralMsg::User(text) => Some(text.as_str()),
            NeutralMsg::Assistant { .. } | NeutralMsg::ToolResults(_) => None,
        })
        .collect()
}

#[tokio::test]
async fn the_users_message_is_kept_for_later_steps() {
    // The client sends the message, and what's attached to it, only once.
    let mut client = FakeClient::new(vec![]);
    let mut request = follow_up_request(vec![], "Run ./setup.sh and answer y");
    request.input.as_mut().unwrap().context = Some(api::InputContext {
        selected_text: vec![api::input_context::SelectedText {
            text: "answer y".into(),
        }],
        ..Default::default()
    });
    client
        .turn(
            request,
            then_done(tool_call(
                "tc-1",
                "run_shell_command",
                json!({ "command": "./setup.sh" }),
            )),
        )
        .await;

    // The next step only brings the tool's result; the model still sees the ask.
    let conversation = client
        .turn(
            tool_results_request(vec![], vec![shell_result("tc-1", "Continue? [y/N]")]),
            says_done(),
        )
        .await;
    let users = user_turns(&conversation);
    assert_eq!(users.len(), 1, "{users:#?}");
    assert!(
        users[0].contains("Run ./setup.sh and answer y"),
        "{users:#?}"
    );
    assert!(users[0].contains("[Attached selection]"), "{users:#?}");

    // A later message is recorded after it, once.
    let conversation = client
        .turn(follow_up_request(vec![], "thanks"), says_done())
        .await;
    let users = user_turns(&conversation);
    assert_eq!(users.len(), 2, "{users:#?}");
    assert_eq!(users[1], "thanks");
}

/// `request` from a client that lists the tools for CLI subagents as Warp's
/// does (`get_supported_cli_agent_tools`), hand-back included.
fn offering_transfer(mut request: api::Request) -> api::Request {
    use api::ToolType as T;
    request.settings = Some(api::request::Settings {
        supported_cli_agent_tools: [
            T::WriteToLongRunningShellCommand,
            T::ReadShellCommandOutput,
            T::Grep,
            T::FileGlob,
            T::FileGlobV2,
            T::TransferShellCommandControlToUser,
            T::ReadFiles,
            T::SearchCodebase,
        ]
        .into_iter()
        .map(|t| t as i32)
        .collect(),
        ..Default::default()
    });
    request
}

/// The `transfer_shell_command_control_to_user` calls in `task`.
fn transfers(task: &api::Task) -> Vec<&str> {
    task.messages
        .iter()
        .filter_map(|m| match &m.message {
            Some(api::message::Message::ToolCall(api::message::ToolCall {
                tool: Some(api::message::tool_call::Tool::TransferShellCommandControlToUser(t)),
                ..
            })) => Some(t.reason.as_str()),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn a_subagent_that_stops_hands_the_command_to_the_user() {
    let history = vec![
        user_query("start the server"),
        shell_call("tc-1", "npm start"),
    ];
    let mut client = FakeClient::new(history.clone());

    // The model says it's done but the command keeps running.
    client
        .turn(
            offering_transfer(tool_results_request(history, vec![still_running("tc-1")])),
            vec![
                crate::providers::ProviderEvent::TextDelta("The server is up.".into()),
                crate::providers::ProviderEvent::Done,
            ],
        )
        .await;
    let subtask_id = client.subagent_calls()[0].0.task_id.clone();
    assert_eq!(
        transfers(client.task(&subtask_id)),
        vec!["The server is up."]
    );
    assert!(
        !client.subagent_calls()[0].1,
        "the subagent waits for the user"
    );

    // The command finishes while the user has it; the subagent ends with that.
    let transfer_id = client
        .task(&subtask_id)
        .messages
        .iter()
        .find_map(|m| match &m.message {
            Some(api::message::Message::ToolCall(call)) => Some(call.tool_call_id.clone()),
            _ => None,
        })
        .unwrap();
    let finished = api::request::input::ToolCallResult {
        tool_call_id: transfer_id,
        result: Some(
            api::request::input::tool_call_result::Result::TransferShellCommandControlToUser(
                api::TransferShellCommandControlToUserResult {
                    result: Some(
                        api::transfer_shell_command_control_to_user_result::Result::CommandFinished(
                            api::ShellCommandFinished {
                                output: "stopped".into(),
                                exit_code: 130,
                                command_id: "block-7".into(),
                                ..Default::default()
                            },
                        ),
                    ),
                },
            ),
        ),
    };
    let conversation = client
        .turn(
            offering_transfer(tool_results_request(vec![], vec![finished])),
            says_done(),
        )
        .await;
    assert!(
        result_contents(&conversation)
            .last()
            .unwrap()
            .contains("finished while the user had it"),
        "{conversation:#?}"
    );
    assert!(
        client.subagent_calls()[0].1,
        "the subagent should have ended"
    );
    assert!(client.reply_is_in_root(), "{:#?}", client.tasks);
}

#[tokio::test]
async fn without_the_hand_back_tool_a_stopping_subagent_just_ends() {
    let history = vec![
        user_query("start the server"),
        shell_call("tc-1", "npm start"),
    ];
    let mut client = FakeClient::new(history.clone());
    client
        .turn(
            tool_results_request(history, vec![still_running("tc-1")]),
            says_done(),
        )
        .await;
    assert!(
        client.subagent_calls()[0].1,
        "the subagent should have ended"
    );
    assert!(transfers(&client.tasks[1]).is_empty());
}

/// The tools the provider was offered.
fn tool_names(conversation: &crate::model::Conversation) -> Vec<&str> {
    conversation
        .tools
        .iter()
        .map(|tool| tool.name.as_str())
        .collect()
}

/// Whether `task` has the user's message `text`.
fn has_user_query(task: &api::Task, text: &str) -> bool {
    task.messages
        .iter()
        .any(|m| matches!(&m.message, Some(api::message::Message::UserQuery(q)) if q.query == text))
}

/// A message typed while the agent follows a command: the client sends it to
/// that command's subagent.
fn message_to_subagent(text: &str) -> api::Request {
    let mut request = offering_transfer(follow_up_request(vec![], text));
    if let Some(api::request::input::Type::UserInputs(inputs)) =
        &mut request.input.as_mut().unwrap().r#type
        && let Some(api::request::input::user_inputs::user_input::Input::UserQuery(query)) =
            &mut inputs.inputs[0].input
    {
        query.intended_agent = api::AgentType::Cli as i32;
    }
    request
}

#[tokio::test]
async fn a_message_to_the_subagent_stays_with_it() {
    let history = vec![
        user_query("reset the config"),
        shell_call("tc-1", "./setup.sh"),
    ];
    let mut client = FakeClient::new(history.clone());
    client
        .turn(
            offering_transfer(tool_results_request(history, vec![still_running("tc-1")])),
            then_done(tool_call(
                "tc-2",
                "read_shell_command_output",
                json!({ "command_id": "block-7" }),
            )),
        )
        .await;
    let subtask_id = client.subagent_calls()[0].0.task_id.clone();

    // The user changes their mind while the agent follows the command. The
    // answer goes in the subagent, where the client can ask to approve it.
    let conversation = client
        .turn(
            message_to_subagent("answer n instead"),
            then_done(tool_call(
                "tc-3",
                "write_to_long_running_shell_command",
                json!({ "command_id": "block-7", "input": "n" }),
            )),
        )
        .await;
    assert!(
        user_turns(&conversation)
            .last()
            .unwrap()
            .contains("answer n instead")
    );
    assert!(
        !client.subagent_calls()[0].1,
        "the subagent should keep going"
    );
    assert_eq!(client.task_of_call("tc-3"), subtask_id);
    assert!(has_user_query(client.task(&subtask_id), "answer n instead"));
    // It gets the tools a subagent can use.
    let tools = tool_names(&conversation);
    assert!(
        tools.contains(&"transfer_shell_command_control_to_user"),
        "{tools:?}"
    );
    assert!(!tools.contains(&"run_shell_command"), "{tools:?}");

    // The script ends; the agent gets its tools back, and what the user said
    // in the subagent stays in the conversation.
    let conversation = client
        .turn(
            offering_transfer(tool_results_request(
                vec![],
                vec![read_finished("tc-3", "Cancelled.")],
            )),
            says_done(),
        )
        .await;
    assert!(
        client.subagent_calls()[0].1,
        "the subagent should have ended"
    );
    assert!(client.reply_is_in_root(), "{:#?}", client.tasks);
    let tools = tool_names(&conversation);
    assert!(tools.contains(&"run_shell_command"), "{tools:?}");
    assert!(
        !tools.contains(&"transfer_shell_command_control_to_user"),
        "{tools:?}"
    );
    let conversation = client
        .turn(follow_up_request(vec![], "thanks"), says_done())
        .await;
    let contents = result_contents(&conversation);
    assert!(
        contents.last().unwrap().contains("User: answer n instead"),
        "{contents:#?}"
    );
}

#[tokio::test]
async fn asking_about_a_running_command_starts_a_subagent_for_it() {
    use api::request::input::user_inputs::user_input::Input;
    let mut client = FakeClient::new(vec![user_query("hi"), agent_text("Hello.")]);

    // The user started a build themselves and asks about it while it runs.
    // The client sends the command with the message, and waits for the
    // server's subtask to replace the one it started.
    let mut request = offering_transfer(follow_up_request(vec![], ""));
    request.input.as_mut().unwrap().r#type = Some(api::request::input::Type::UserInputs(
        api::request::input::UserInputs {
            inputs: vec![api::request::input::user_inputs::UserInput {
                input: Some(Input::CliAgentUserQuery(
                    api::request::input::CliAgentUserQuery {
                        user_query: Some(api::request::input::UserQuery {
                            query: "is it done yet?".into(),
                            intended_agent: api::AgentType::Cli as i32,
                            ..Default::default()
                        }),
                        running_command: Some(api::RunningShellCommand {
                            command: "npm run build".into(),
                            snapshot: Some(api::LongRunningShellCommandSnapshot {
                                output: "Building...".into(),
                                command_id: "block-7".into(),
                                ..Default::default()
                            }),
                        }),
                        run_shell_command_tool_call_id: String::new(),
                    },
                )),
            }],
        },
    ));
    let conversation = client
        .turn(
            request,
            then_done(tool_call(
                "tc-1",
                "read_shell_command_output",
                json!({ "command_id": "block-7" }),
            )),
        )
        .await;
    let users = user_turns(&conversation);
    let asked = users.last().unwrap();
    assert!(asked.contains("npm run build"), "{users:#?}");
    assert!(asked.contains("Building..."), "{users:#?}");
    assert!(asked.contains("block-7"), "{users:#?}");
    assert!(asked.contains("is it done yet?"), "{users:#?}");

    // A subagent follows the command, with the message and the wait in it.
    let subagents = client.subagent_calls();
    assert_eq!(subagents.len(), 1, "{:#?}", client.tasks);
    assert!(matches!(
        &subagents[0].0.metadata,
        Some(api::message::tool_call::subagent::Metadata::Cli(cli)) if cli.command_id == "block-7"
    ));
    let subtask_id = subagents[0].0.task_id.clone();
    assert_eq!(
        client
            .task(&subtask_id)
            .dependencies
            .as_ref()
            .unwrap()
            .parent_task_id,
        "task-1"
    );
    assert!(has_user_query(client.task(&subtask_id), "is it done yet?"));
    assert_eq!(client.task_of_call("tc-1"), subtask_id);

    // The next step still has the question and the command.
    let conversation = client
        .turn(
            offering_transfer(tool_results_request(
                vec![],
                vec![read_finished("tc-1", "Built.")],
            )),
            says_done(),
        )
        .await;
    let users = user_turns(&conversation);
    let asked = users.last().unwrap();
    assert!(asked.contains("Building..."), "{users:#?}");
    assert!(asked.contains("is it done yet?"), "{users:#?}");
    assert!(
        client.subagent_calls()[0].1,
        "the subagent should have ended"
    );

    // And after the subagent ends, the question is still in the conversation.
    let conversation = client
        .turn(follow_up_request(vec![], "thanks"), says_done())
        .await;
    let contents = result_contents(&conversation);
    assert!(
        contents.last().unwrap().contains("User: is it done yet?"),
        "{contents:#?}"
    );
}

#[tokio::test]
async fn a_hand_back_that_fails_ends_the_subagent() {
    let history = vec![
        user_query("start the server"),
        shell_call("tc-1", "npm start"),
    ];
    let mut client = FakeClient::new(history.clone());
    client
        .turn(
            offering_transfer(tool_results_request(history, vec![still_running("tc-1")])),
            vec![
                crate::providers::ProviderEvent::TextDelta("The server is up.".into()),
                crate::providers::ProviderEvent::Done,
            ],
        )
        .await;
    let subtask_id = client.subagent_calls()[0].0.task_id.clone();
    let transfer_id = client
        .task(&subtask_id)
        .messages
        .iter()
        .find_map(|m| match &m.message {
            Some(api::message::Message::ToolCall(call)) => Some(call.tool_call_id.clone()),
            _ => None,
        })
        .unwrap();

    // The command is gone by the time the client hands it over.
    let gone = api::request::input::ToolCallResult {
        tool_call_id: transfer_id,
        result: Some(
            api::request::input::tool_call_result::Result::TransferShellCommandControlToUser(
                api::TransferShellCommandControlToUserResult {
                    result: Some(
                        api::transfer_shell_command_control_to_user_result::Result::Error(
                            api::ShellCommandError {
                                r#type: Some(api::shell_command_error::Type::CommandNotFound(())),
                            },
                        ),
                    ),
                },
            ),
        ),
    };
    client
        .turn(
            offering_transfer(tool_results_request(vec![], vec![gone])),
            says_done(),
        )
        .await;
    assert!(
        client.subagent_calls()[0].1,
        "the subagent should have ended"
    );
    assert!(client.reply_is_in_root(), "{:#?}", client.tasks);
    assert_eq!(transfers(client.task(&subtask_id)).len(), 1);
}

#[tokio::test]
async fn the_same_message_again_is_kept_unless_it_was_resent() {
    let selection = |text: &str| api::InputContext {
        selected_text: vec![api::input_context::SelectedText { text: text.into() }],
        ..Default::default()
    };
    // A turn that recorded the message and then failed.
    let history = vec![message_with(api::message::Message::UserQuery(
        api::message::UserQuery {
            query: "inspect this".into(),
            context: Some(selection("first")),
            ..Default::default()
        },
    ))];
    let records = |actions: &[api::client_action::Action]| {
        actions.iter().any(|action| {
            matches!(action, api::client_action::Action::AddMessagesToTask(add)
                if add.messages.iter().any(|m| matches!(m.message, Some(api::message::Message::UserQuery(_)))))
        })
    };

    // The user sends it again, about something else: it's a new message.
    let mut again = follow_up_request(history.clone(), "inspect this");
    again.input.as_mut().unwrap().context = Some(selection("second"));
    let (actions, conversation) = run_fake_turn(&again, says_done()).await;
    assert!(records(&actions));
    let users = user_turns(&conversation);
    assert!(users.last().unwrap().contains("second"), "{users:#?}");

    // The same request again isn't recorded or shown twice.
    let mut resent = follow_up_request(history, "inspect this");
    resent.input.as_mut().unwrap().context = Some(selection("first"));
    let (actions, conversation) = run_fake_turn(&resent, says_done()).await;
    assert!(!records(&actions));
    let users = user_turns(&conversation);
    assert_eq!(users.len(), 1, "{users:#?}");
    assert_eq!(users[0].matches("inspect this").count(), 1, "{users:#?}");
}

#[tokio::test]
async fn after_answering_the_user_the_subagent_keeps_following_the_command() {
    let history = vec![
        user_query("run the build and tell me when it's done"),
        shell_call("tc-1", "./build.sh"),
    ];
    let mut client = FakeClient::new(history.clone());
    client
        .turn(
            offering_transfer(tool_results_request(history, vec![still_running("tc-1")])),
            then_done(tool_call(
                "tc-2",
                "read_shell_command_output",
                json!({ "command_id": "block-7" }),
            )),
        )
        .await;
    let subtask_id = client.subagent_calls()[0].0.task_id.clone();

    // The user asks how it's going; the agent answers in text only.
    client
        .turn(
            message_to_subagent("how far along is it?"),
            vec![
                crate::providers::ProviderEvent::TextDelta(
                    "Still compiling. I'll tell you when it's done.".into(),
                ),
                crate::providers::ProviderEvent::Done,
            ],
        )
        .await;

    // It goes back to waiting for the build instead of handing it over.
    let subtask = client.task(&subtask_id);
    assert!(transfers(subtask).is_empty(), "{subtask:#?}");
    let wait = subtask
        .messages
        .iter()
        .rev()
        .find_map(|m| match &m.message {
            Some(api::message::Message::ToolCall(api::message::ToolCall {
                tool_call_id,
                tool: Some(api::message::tool_call::Tool::ReadShellCommandOutput(read)),
            })) => Some((tool_call_id.clone(), read.clone())),
            _ => None,
        })
        .expect("a wait on the command");
    assert_eq!(wait.1.command_id, "block-7");
    assert!(matches!(
        wait.1.delay,
        Some(api::message::tool_call::read_shell_command_output::Delay::OnCompletion(()))
    ));
    assert!(
        !client.subagent_calls()[0].1,
        "the subagent should keep going"
    );

    // When the build finishes, the agent reports it.
    client
        .turn(
            offering_transfer(tool_results_request(
                vec![],
                vec![read_finished(&wait.0, "Build finished.")],
            )),
            says_done(),
        )
        .await;
    assert!(
        client.subagent_calls()[0].1,
        "the subagent should have ended"
    );
    assert!(client.reply_is_in_root(), "{:#?}", client.tasks);
}
