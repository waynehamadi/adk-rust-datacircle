//! Four [ADK-Rust](https://github.com/zavora-ai/adk-rust) tools on Datacircle's open API: find the best GTM APIs.
//!
//! We benchmark all the GTM APIs and we put the results on our website, <https://datacircle.dev>. The API needs no key
//! and no account: <https://api.datacircle.dev/v1> (its spec: <https://api.datacircle.dev/v1/openapi.json>).
//!
//! | Tool | Call | What it gives |
//! |---|---|---|
//! | `datacircle_list_apis` | `GET /apis` | every API on the sheet, its slug and its best plan |
//! | `datacircle_best_plans` | `GET /apis/{slug}/best` | an API's plans, best first |
//! | `datacircle_search_plans` | `GET /plans` | plans by API, provider or plan name, by score, name or price |
//! | `datacircle_provider` | `GET /providers/{slug}?plans=best` | the APIs one provider sells, its rank and its best plan on each |
//!
//! Each is an [`adk_core::Tool`], read-only and safe to run at once with others. [`Datacircle::toolset`] gives the four
//! for an `LlmAgentBuilder`'s `.toolset(...)`, [`Datacircle::tools`] each for its `.tool(...)` beside an app's own. A
//! call that gives no data fails with an [`AdkError`] whose words say what to send instead: the agent hands the model
//! `{"error": ...}` with them, and its run goes on.
//!
//! ```no_run
//! use std::sync::Arc;
//!
//! use adk_rust::prelude::*;
//! use adk_rust_datacircle::Datacircle;
//!
//! # async fn run() -> AnyhowResult<()> {
//! let model = GeminiModel::new(&std::env::var("GOOGLE_API_KEY")?, "gemini-3.7-flash")?;
//! let agent = LlmAgentBuilder::new("gtm_api_advisor")
//!     .instruction("You help people choose GTM APIs, with Datacircle's scores, plans and prices.")
//!     .model(Arc::new(model))
//!     .toolset(Arc::new(Datacircle::new().toolset()))
//!     .build()?;
//! # let _ = agent;
//! # Ok(())
//! # }
//! ```

// The README's examples, compiled as doc tests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

mod client;
mod error;
mod logic;
mod tools;

pub use client::BASE_URL;
pub use error::Error;
pub use logic::{BestPlansArgs, ListApisArgs, ProviderArgs, SearchPlansArgs};

use std::{sync::Arc, time::Duration};

use adk_core::{AdkError, ReadonlyContext, Tool, ToolContext, Toolset};
use async_trait::async_trait;
use serde_json::Value;

/// The four tools' names, in the order the crate gives them.
pub const NAMES: [&str; 4] = [
    tools::LIST_APIS,
    tools::BEST_PLANS,
    tools::SEARCH_PLANS,
    tools::PROVIDER,
];

/// Datacircle's open API: its tools as ADK-Rust takes them, and its calls. Cheap to clone: its clones, and the tools it
/// gives, share one HTTP client.
#[derive(Clone, Debug)]
pub struct Datacircle {
    client: Arc<client::Client>,
}

impl Default for Datacircle {
    fn default() -> Self {
        Self::new()
    }
}

impl Datacircle {
    /// Calls [`BASE_URL`], each call waiting 30 s at most.
    pub fn new() -> Self {
        Self::builder().build()
    }

    /// Sets where the tools call, and how long a call may take.
    pub fn builder() -> DatacircleBuilder {
        DatacircleBuilder::default()
    }

    /// The four tools, each for an `LlmAgentBuilder`'s `.tool(...)` beside an app's own.
    pub fn tools(&self) -> Vec<Arc<dyn Tool>> {
        NAMES
            .iter()
            .filter_map(|name| self.tool(name))
            .map(|tool| Arc::new(tool) as Arc<dyn Tool>)
            .collect()
    }

    /// The four tools as one toolset named `datacircle`, for an `LlmAgentBuilder`'s `.toolset(...)`.
    pub fn toolset(&self) -> DatacircleToolset {
        DatacircleToolset { tools: self.tools() }
    }

    /// One of the four by its name, like `datacircle_best_plans`; `None` for another name.
    pub fn tool(&self, name: &str) -> Option<DatacircleTool> {
        let (name, about) = tools::ABOUT.iter().find(|(known, _)| *known == name)?;
        Some(DatacircleTool {
            name,
            about,
            client: Arc::clone(&self.client),
        })
    }

    /// Runs one tool by its name with its arguments as a model sent them: a JSON object, or its main argument as text.
    pub async fn call(&self, name: &str, arguments: Value) -> Result<Value, Error> {
        tools::call(&self.client, name, &tools::input(name, arguments)).await
    }

    /// `datacircle_list_apis`: the APIs on the sheet, those whose name holds the most of `query`'s words first.
    pub async fn list_apis(&self, args: ListApisArgs) -> Result<Value, Error> {
        logic::list_apis(&self.client, args).await
    }

    /// `datacircle_best_plans`: an API's plans, best first.
    pub async fn best_plans(&self, args: BestPlansArgs) -> Result<Value, Error> {
        logic::best_plans(&self.client, args).await
    }

    /// `datacircle_search_plans`: the plans of every API or one, by provider or plan name.
    pub async fn search_plans(&self, args: SearchPlansArgs) -> Result<Value, Error> {
        logic::search_plans(&self.client, args).await
    }

    /// `datacircle_provider`: the APIs one provider sells and its rank on each, its best rank first.
    pub async fn provider(&self, args: ProviderArgs) -> Result<Value, Error> {
        logic::provider(&self.client, args).await
    }
}

/// One of the four tools of a [`Datacircle`]: its name, its description, its arguments' JSON schema, and its call,
/// which gives the API's JSON, or fails with words that say what to send instead.
#[derive(Clone, Debug)]
pub struct DatacircleTool {
    name: &'static str,
    about: &'static str,
    client: Arc<client::Client>,
}

#[async_trait]
impl Tool for DatacircleTool {
    fn name(&self) -> &str {
        self.name
    }

    fn description(&self) -> &str {
        self.about
    }

    fn parameters_schema(&self) -> Option<Value> {
        Some(tools::parameters(self.name))
    }

    fn is_read_only(&self) -> bool {
        true
    }

    fn is_concurrency_safe(&self) -> bool {
        true
    }

    async fn execute(&self, _ctx: Arc<dyn ToolContext>, args: Value) -> adk_core::Result<Value> {
        tools::call(&self.client, self.name, &tools::input(self.name, args))
            .await
            .map_err(AdkError::from)
    }
}

/// The four tools of a [`Datacircle`] as one [`Toolset`] named `datacircle`, the same on every turn.
#[derive(Clone)]
pub struct DatacircleToolset {
    tools: Vec<Arc<dyn Tool>>,
}

impl std::fmt::Debug for DatacircleToolset {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DatacircleToolset").field("tools", &NAMES).finish()
    }
}

#[async_trait]
impl Toolset for DatacircleToolset {
    fn name(&self) -> &str {
        "datacircle"
    }

    async fn tools(&self, _ctx: Arc<dyn ReadonlyContext>) -> adk_core::Result<Vec<Arc<dyn Tool>>> {
        Ok(self.tools.clone())
    }
}

/// Builds a [`Datacircle`]: where it calls and how long a call may take.
#[derive(Debug, Default)]
pub struct DatacircleBuilder {
    base_url: Option<String>,
    timeout: Option<Duration>,
    http: Option<reqwest::Client>,
}

impl DatacircleBuilder {
    /// The API's address, [`BASE_URL`] when left out.
    pub fn base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self
    }

    /// How long one call may take, 30 s when left out. A 429 is waited for once on top of it, as its Retry-After
    /// says, a minute at most.
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    /// An HTTP client of the app's own (its proxy, its TLS): its own timeout then holds, [`Self::timeout`] none.
    pub fn http_client(mut self, http: reqwest::Client) -> Self {
        self.http = Some(http);
        self
    }

    /// The [`Datacircle`] these settings make.
    pub fn build(self) -> Datacircle {
        let base = self
            .base_url
            .unwrap_or_else(|| BASE_URL.to_owned())
            .trim_end_matches('/')
            .to_owned();
        let http = self.http.unwrap_or_else(|| {
            reqwest::Client::builder()
                .timeout(self.timeout.unwrap_or(Duration::from_secs(30)))
                .build()
                .unwrap_or_default()
        });
        Datacircle {
            client: Arc::new(client::Client::new(base, http)),
        }
    }
}
