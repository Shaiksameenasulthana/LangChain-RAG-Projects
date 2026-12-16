import pytest

from rag_projects.resume_search import Assessment, InterviewQuestions, ResumeIndex, match_candidates


@pytest.fixture
def index(root, embeddings):
    return ResumeIndex(root / "data" / "resumes", embeddings)


def test_index_loads_all_resumes(index):
    assert len(index.texts) == 6


def test_rank_returns_unique_top_n(index):
    matches = index.rank("python machine learning engineer", top_n=3)
    assert len(matches) == 3
    assert len({m.file for m in matches}) == 3


def test_match_candidates_attaches_assessment_and_sorts(index, fake_llm):
    assessment = Assessment(
        name="X", skills=["python"], years_experience=3, fit_score=80, strengths=["a"], gaps=[]
    )
    llm = fake_llm(structured={Assessment: assessment})
    matches = match_candidates(index, "data analyst", top_n=2, llm=llm)
    assert len(matches) == 2 and all(m.assessment.fit_score == 80 for m in matches)


def test_interview_questions(index, fake_llm):
    llm = fake_llm(structured={InterviewQuestions: InterviewQuestions(questions=["Why?", "How?"])})
    assert index_questions(index, llm) == ["Why?", "How?"]


def index_questions(index, llm):
    from rag_projects.resume_search import interview_questions

    return interview_questions(index, "resume_02_daniel_okoye.txt", "ML Engineer", llm=llm)


def test_interview_questions_unknown_file(index, fake_llm):
    from rag_projects.resume_search import interview_questions

    with pytest.raises(KeyError):
        interview_questions(index, "nope.txt", "Role", llm=fake_llm())


def test_assessment_score_is_bounded():
    with pytest.raises(ValueError):
        Assessment(name="X", skills=[], years_experience=1, fit_score=150, strengths=[], gaps=[])
