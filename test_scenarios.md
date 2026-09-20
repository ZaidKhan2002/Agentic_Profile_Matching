# Test Conversation Scenarios

Each scenario below was run against `matching_agent.py` using `job_descriptions/jd_01.txt` 
(Backend Developer, Pinnacle Financial Systems, must-have: Python/SQL/AWS, 5+ years) unless 
otherwise noted. These demonstrate the agent's routing across all conditional edges.

## Scenario 1: Standard initial screening (happy path)
**Flow:** START → parse_jd → extract_requirements → search_resumes → generate_report → 
final_recommendation → human_feedback → END

**Input:** (initial JD load only, then `"done"`)
**Result:** 10 candidates found, ranked by hybrid score, with detailed reports and hire/no-hire 
verdicts for the top 5. Top candidate: Marcus Eduardo Renteria (72/100).

---

## Scenario 2: Compare candidates
**User message:** `"compare the top 3"`
**Routes to:** `compare` node
**Result:** Head-to-head comparison of the top 3 candidates, highlighting differences in 
skills and experience depth.

---

## Scenario 3: Explain ranking
**User message:** `"why did Marcus rank higher than Mateo?"`
**Routes to:** `explain_ranking` node
**Result:** Agent explains the score gap by referencing both candidates' matched skills — 
Marcus has all 3 must-have skills (Python/SQL/AWS), Mateo is missing Python.

---

## Scenario 4: Generate interview questions
**User message:** `"give me interview questions for Rajesh"`
**Routes to:** `generate_interview_questions` node
**Result:** 5 tailored screening questions probing Rajesh's AWS depth specifically, since 
his report flagged it as a relative weak point despite meeting the skill requirement.

---

## Scenario 5: Iterative refinement (changed requirement)
**User message:** `"actually I only need 3+ years of experience, not 5+"`
**Routes to:** `extract_requirements` (loops back through search_resumes → generate_report → 
final_recommendation)
**Result:** Requirements updated (`min_years_experience: 3`, must-have skills preserved), 
candidate pool changed to include previously-excluded candidates with 3-4 years of experience.

---

## Scenario 6: Ending the conversation
**User message:** `"done"`
**Routes to:** `END`
**Result:** Conversation terminates cleanly, no further nodes execute.

---

## Known edge cases handled
- **LLM safety-tag leakage:** `openrouter/free` occasionally returns `"User Safety: safe"` 
  instead of real content. Handled with a retry in `generate_report` and `final_recommendation`.
- **Markdown-fenced JSON:** LLM sometimes wraps JSON responses in ` ```json ` fences despite 
  instructions not to. Handled with `strip_json_fence()` before parsing.
- **Silent field-dropping on refinement:** Early testing showed the LLM could drop 
  `must_have_skills` when only asked to change years of experience. Fixed with explicit 
  prompt wording plus a code-level safety net that restores previous values.