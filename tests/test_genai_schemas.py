import pytest
from pydantic import ValidationError
from app.schemas import CandidateProfileExtraction, SupportTicketExtraction


def test_support_ticket_valid():
    ticket = SupportTicketExtraction(
        customer_name="Karthik",
        category="authentication",
        priority="critical",
        sentiment="frustrated",
        summary="Production API returning 401 on /users/me after token refresh.",
        action_items=["Inspect JWT refresh validation"],
    )
    assert ticket.priority == "critical"


def test_support_ticket_rejects_invalid_priority():
    with pytest.raises(ValidationError):
        SupportTicketExtraction(
            category="authentication",
            priority="urgent_now",
            sentiment="angry",
            summary="API down",
        )


def test_candidate_profile_valid():
    profile = CandidateProfileExtraction(
        full_name="Ananya Sharma",
        total_years_experience=3.5,
        primary_skills=["Python", "FastAPI", "SQL", "Docker"],
        highest_education="B.Tech in Computer Science",
        recommended_track="backend_platform",
    )
    assert profile.recommended_track == "backend_platform"


def test_candidate_profile_rejects_invalid_track():
    with pytest.raises(ValidationError):
        CandidateProfileExtraction(
            full_name="Ananya Sharma",
            total_years_experience=2.0,
            primary_skills=["Python"],
            recommended_track="frontend_design",
        )