## Agent State Machine

```mermaid
stateDiagram-v2
    [*] --> parse_jd
    parse_jd --> extract_requirements
    extract_requirements --> search_resumes
    search_resumes --> generate_report
    generate_report --> final_recommendation
    final_recommendation --> human_feedback

    human_feedback --> extract_requirements: refine_requirements
    human_feedback --> search_resumes: research
    human_feedback --> compare: compare
    human_feedback --> interview_questions: interview_questions
    human_feedback --> explain: explain
    human_feedback --> [*]: end

    compare --> human_feedback
    interview_questions --> human_feedback
    explain --> human_feedback
```