#[tokio::main]
async fn main() -> anyhow::Result<()> {
    clauseguard_runner::run().await
}
