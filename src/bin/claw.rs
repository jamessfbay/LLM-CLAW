use clap::{Args, Parser, Subcommand};
use llm_claw_rs::{Result, acquire, atomic, id, json_file, now, pack, rpc, runtime};
use serde_json::json;
use std::path::PathBuf;

#[derive(Parser)]
#[command(name = "llm-claw", version)]
struct Cli {
    #[arg(long, global = true)]
    workspace: Option<PathBuf>,
    #[arg(short, long, global = true)]
    output: Option<PathBuf>,
    #[command(subcommand)]
    cmd: Cmd,
}
#[derive(Subcommand)]
enum Cmd {
    Providers {
        #[command(subcommand)]
        command: Providers,
    },
    Task {
        #[command(subcommand)]
        command: Task,
    },
    Run(Job),
    /// Internal bridge for Python acquisition; takes a pack on stdin.
    Attest,
    /// Verify an archived pack without writing a KG artifact.
    CheckExport,
    Learn {
        /// Evaluate independently reviewed, SHA-pinned labels in strict mode.
        #[arg(long, requires = "pin", conflicts_with = "historical")]
        outcomes: Option<PathBuf>,
        #[arg(long, requires = "outcomes")]
        pin: Option<String>,
        /// Replay legacy observer packs for diagnostics only. Cannot produce an installable order.
        #[arg(long)]
        historical: bool,
        /// Include hash-only review candidates for unique moved quotes.
        #[arg(long, requires = "historical")]
        suggest_offsets: bool,
    },
    ExportKg(Job),
    Merge {
        #[arg(required=true,num_args=2..)]
        files: Vec<PathBuf>,
    },
    Rpc {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value_t = 7401)]
        port: u16,
    },
}
#[derive(Subcommand)]
enum Providers {
    List,
}
#[derive(Subcommand)]
enum Task {
    Create { file: PathBuf },
}
#[derive(Args)]
struct Job {
    file: PathBuf,
    #[arg(long)]
    event_stream: bool,
    #[arg(long, requires = "event_stream")]
    runtime_context: Option<PathBuf>,
    #[arg(long, requires = "event_stream")]
    idempotency_key: Option<String>,
    #[arg(long, hide = true)]
    runtime_flags_after_command: bool,
}
fn run() -> Result<()> {
    let cli = Cli::parse();
    let workspace = cli
        .workspace
        .or_else(|| std::env::var_os("LLM_CLAW_WORKSPACE").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("."));
    let root = || runtime::root(&workspace);
    let export = matches!(cli.cmd, Cmd::ExportKg(_));
    let out = match cli.cmd {
        Cmd::CheckExport => {
            let pack: serde_json::Value =
                serde_json::from_reader(std::io::stdin().lock()).map_err(|_| "invalid_pack")?;
            pack::export(&pack, &root()?)?
        }
        Cmd::Attest => {
            let mut pack: serde_json::Value =
                serde_json::from_reader(std::io::stdin().lock()).map_err(|_| "invalid_pack")?;
            llm_claw_rs::truth::apply(&mut pack, &root()?, true)?;
            pack
        }
        Cmd::Learn {
            historical,
            suggest_offsets,
            outcomes,
            pin,
        } => match (outcomes, pin) {
            (Some(path), Some(pin)) => llm_claw_rs::feedback::evaluate(&root()?, &path, &pin)?,
            _ => llm_claw_rs::learning::evaluate(&root()?, historical, suggest_offsets)?,
        },
        Cmd::Rpc { host, port } => return rpc::serve(root()?, &host, port),
        Cmd::Providers { .. } => llm_claw_rs::discovery::providers(),
        Cmd::Task {
            command: Task::Create { file },
        } => {
            let mut input = json_file(&file)?;
            acquire::validate(&input)?;
            if input["id"].is_null() {
                input["id"] = json!(id("task"));
            }
            if input["created_at"].is_null() {
                input["created_at"] = json!(now());
            }
            input
        }
        Cmd::Merge { files } => pack::merge(
            json_file(&files[0])?,
            files[1..]
                .iter()
                .map(|p| json_file(p))
                .collect::<Result<_>>()?,
        )?,
        Cmd::Run(job) | Cmd::ExportKg(job) => {
            let input = json_file(&job.file)?;
            if job.event_stream {
                let ctx = json_file(&job.runtime_context.ok_or("runtime_context_required")?)?;
                return runtime::stream(
                    &root()?,
                    input,
                    export,
                    &ctx,
                    job.idempotency_key.as_deref(),
                );
            }
            runtime::execute(&root()?, input, export, None)?
        }
    };
    if let Some(path) = cli.output {
        atomic(&path, &serde_json::to_vec_pretty(&out).unwrap())?;
    } else {
        println!("{out}");
    }
    Ok(())
}
fn main() {
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build_global()
        .unwrap();
    if let Err(e) = run() {
        eprintln!("{}", json!({"error":e}));
        std::process::exit(1);
    }
}
