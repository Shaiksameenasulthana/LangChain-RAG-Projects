from rag_projects import basics
from rag_projects.cli import build_parser, main


def test_explain_chain(fake_llm):
    assert basics.explain("gravity", llm=fake_llm("It pulls things together.")) == (
        "It pulls things together."
    )


def test_skills_for_role_structured(fake_llm):
    expected = basics.SkillList(role="DevOps Engineer", skills=["Docker", "CI/CD"])
    llm = fake_llm(structured={basics.SkillList: expected})
    assert basics.skills_for_role("DevOps Engineer", llm=llm) == expected


def test_list_items_parses_commas(fake_llm):
    assert basics.list_items("fruits", 3, llm=fake_llm("apple, banana, cherry")) == [
        "apple",
        "banana",
        "cherry",
    ]


def test_stream_yields_text(fake_llm):
    assert "".join(basics.stream_explain("x", llm=fake_llm("hello world"))) == "hello world"


def test_parser_has_all_commands():
    parser = build_parser()
    for cmd in ("basics", "init-db", "ingest", "ask", "sql", "resumes", "eval"):
        assert parser.parse_args([cmd] + (["x"] if cmd in {"ingest", "ask", "sql", "resumes"} else []))


def test_cli_reports_missing_api_key(monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert main(["basics"]) == 2
    assert "OPENAI_API_KEY" in capsys.readouterr().err


def test_cli_reports_missing_index(tmp_path, capsys):
    assert main(["ask", "hi", "--index-dir", str(tmp_path / "none")]) == 1
    assert "rag ingest" in capsys.readouterr().err


def test_cli_init_db(tmp_path, capsys):
    target = tmp_path / "x.db"
    assert main(["init-db", "--path", str(target)]) == 0
    assert target.exists()
