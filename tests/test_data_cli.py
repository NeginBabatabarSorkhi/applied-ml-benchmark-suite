"""End-to-end data subcommands using synthetic local files."""

from typer.testing import CliRunner

from mlbench.cli import app


def test_data_cli(local_data):
    _, cfg, source, _, _ = local_data
    runner = CliRunner()

    def data(*args):
        return runner.invoke(app, ["data", *args, "--config", str(cfg)])

    listed = data("list")
    assert listed.exit_code == 0 and "demo\tregression\t2x2" in listed.stdout
    for args in [
        ("verify", "absent"),
        ("verify-all",),
        ("prepare", "demo"),
        ("verify",),
    ]:
        result = data(*args)
        assert result.exit_code == 2 and result.stderr and not result.stdout
        assert "Traceback" not in result.stderr
    for _ in range(2):
        result = data("prepare", "demo", "--source", str(source))
        assert result.exit_code == 0 and result.stdout == "demo: prepared\n"
    for args in [("verify", "demo"), ("verify-all",)]:
        result = data(*args)
        assert result.exit_code == 0 and result.stdout == "demo: verified 2x2\n"
        assert not result.stderr
