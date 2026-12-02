# adk-rust-datacircle

Four [ADK-Rust](https://github.com/zavora-ai/adk-rust) tools on Datacircle's open API: find the best GTM APIs, their plans, prices and providers. No key, no account.

We benchmark all the GTM APIs and we put the results on our website, [datacircle.dev](https://datacircle.dev).

| Tool | Call | What it gives |
|---|---|---|
| `datacircle_list_apis` | `GET /apis` | every API on the sheet, its slug and its best plan |
| `datacircle_best_plans` | `GET /apis/{slug}/best` | an API's plans, best first |
| `datacircle_search_plans` | `GET /plans` | plans by API, provider or plan name, by score, name or price |
| `datacircle_provider` | `GET /providers/{slug}?plans=best` | the APIs one provider sells, its rank and its best plan on each |

The API: <https://api.datacircle.dev/v1>, its spec <https://api.datacircle.dev/v1/openapi.json>, 60 calls a minute from one address.

## Install

```sh
cargo add adk-rust-datacircle --git https://github.com/waynehamadi/adk-rust-datacircle --tag v0.1.1
```

On ADK-Rust 2.0 to 3.0.

## Use

`Datacircle::new().toolset()` gives the four as one toolset for an `LlmAgentBuilder`:

```rust,no_run
use std::sync::Arc;

use adk_rust::futures::StreamExt;
use adk_rust::prelude::*;
use adk_rust::session::{CreateRequest, SessionService};
use adk_rust::{SessionId, UserId};
use adk_rust_datacircle::Datacircle;

# async fn run() -> AnyhowResult<()> {
let model = GeminiModel::new(&std::env::var("GOOGLE_API_KEY")?, "gemini-3.7-flash")?;
let agent = LlmAgentBuilder::new("gtm_api_advisor")
    .instruction("You help people choose GTM APIs, with Datacircle's scores, plans and prices.")
    .model(Arc::new(model))
    .toolset(Arc::new(Datacircle::new().toolset()))
    .build()?;

let sessions = Arc::new(InMemorySessionService::new());
sessions
    .create(CreateRequest {
        app_name: "advisor".into(),
        user_id: "user".into(),
        session_id: Some("s1".into()),
        state: Default::default(),
    })
    .await?;
let runner = Runner::builder()
    .app_name("advisor")
    .agent(Arc::new(agent))
    .session_service(sessions)
    .build()?;
let mut events = runner
    .run(
        UserId::new("user")?,
        SessionId::new("s1")?,
        Content::new("user").with_text("Which email finder API is the best?"),
    )
    .await?;
while let Some(event) = events.next().await {
    if let Some(content) = &event?.llm_response.content {
        for part in &content.parts {
            if let Part::Text { text } = part {
                print!("{text}");
            }
        }
    }
}
# Ok(())
# }
```

Each tool on its own, beside yours, and another address, timeout or HTTP client with `Datacircle::builder()`:

```rust
use std::time::Duration;

use adk_rust::prelude::*;
use adk_rust_datacircle::Datacircle;

let datacircle = Datacircle::builder().timeout(Duration::from_secs(10)).build();
let mut builder = LlmAgentBuilder::new("gtm_api_advisor");
for tool in datacircle.tools() {
    builder = builder.tool(tool); // and your own beside them
}
assert_eq!(datacircle.tools().len(), 4);
```

In a `CodeActAgent` (ADK-Rust's `codeact-monty` feature), the model's Python calls each by `call_tool`, like `call_tool("datacircle_best_plans", {"slug": "email-finder"})`, and a failure raises its words:

```rust,ignore
let agent = CodeActAgent::builder()
    .name("gtm_api_advisor")
    .model(model)
    .runtime(Arc::new(MontyRuntime::new()))
    .toolset(Arc::new(Datacircle::new().toolset()))
    .build()?;
```

`call`, `list_apis`, `best_plans`, `search_plans` and `provider` call the API without an agent.

Each tool is read-only and safe to run at once with others, so `ToolExecutionStrategy::Auto` runs them in parallel. A call that gives no data fails with an `AdkError` whose words say what to send instead (an API's slug, where a provider's plans are): the agent hands the model `{"error": ...}` with them and its run goes on. A 429, a 5xx, a timeout or no answer is marked retryable, for a `RetryBudget`. One 429 is waited for, as its Retry-After says.

## Tests

`cargo test`, and `DATACIRCLE_LIVE=1 cargo test` for the live API: each tool on a stub of the API, and an `LlmAgent` on a scripted model through ADK-Rust's OpenAI-compatible, Ollama and Gemini clients. In `ci/codeact`, the same in a `CodeActAgent` on Monty: one script calls each tool.

## License

MIT
