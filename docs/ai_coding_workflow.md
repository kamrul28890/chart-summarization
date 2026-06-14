# AI-Assisted Coding Workflow — Instruction Sheet
> Steps 1–5: Planning through Implementation

---

## Step 1 — Choose Your Tool and Model

**Primary tool: Claude Code**

Claude Code is the preferred tool because Anthropic consistently has the best available models. The model quality matters more than the tool itself.

**Fallback options (in order of preference):**
- Opencode
- Cursor

**Rule of thumb:** Always default to Claude Code. Only switch to a fallback if Claude Code is unavailable or if you have a specific reason. When a newer, better model becomes available, upgrade to it regardless of the tool.

---

## Step 2 — Capture the Conversation Before Drafting a Plan

**Before you write a single line of a plan, do this first:**

When a discussion, idea, or requirement becomes serious enough to act on, document it. This is a core habit that feeds every step afterward.

- Start discussing the problem with the AI or your teammate
- Once the conversation has enough substance, create a markdown file in the project
- Save it at: `.ai/plans/<feature-name>/<your-git-author-name>/`
- This file becomes your living reference and gets committed to git history

**Why this matters:**
The markdown file lets you and your teammates always reference back to the original thinking. It lives in version control, so anyone can see, improve, or build on it without needing a separate tool.

---

## Step 3 — Write Your Prompt for Planning

**Use Claude Code (or your chosen tool) to generate the plan. Your prompt is the most important input.**

**Prompt structure — follow this format strictly:**

```
One-line goal (single sentence, under one line — no exceptions)

- Note 1
- Note 2
- Detail or constraint
- Detail or constraint
- Thought process item
- Thought process item
- Question for the AI
- Question for the AI
- Instruction
- Instruction
```

**Rules for writing the prompt:**
- The goal must be a single sentence. If you cannot express it in one sentence, your goal is not clear enough yet.
- Everything after the goal is a bullet point. Never use paragraphs in the body.
- Each bullet is a standalone piece of information: a note, a constraint, a thought, a question, or an instruction.
- Chain them together like a conversation — but in bullet form so the AI can segment each point and reason about it independently.
- Do not over-structure or over-label. The AI does not need headers like "Constraints:" or "Questions:" — just bullets in a logical order.

**MCPs and Skills to load (use as needed, not all at once):**

General purpose tools that work well by default:
- Caveman
- Context (context mode)
- Context7
- Findskill
- Superpowers (occasionally)

Load these as you see fit for the task. Do not load everything by default. Pick what is relevant.

---

## Step 4 — Draft and Rinse the Plan

**The AI generates a draft plan. Now you refine it.**

**Where planning guidelines live:**
- Your project repository contains a markdown file with your planning guidelines
- This file has multiple headers explaining what each section of a plan should contain
- Claude Code reads this automatically before writing the plan — you do not need to paste the guidelines into every prompt
- Keep these guidelines loose, not rigid. They are a template and a nudge, not a strict ruleset

**What "lean" means for a plan:**
- Cut anything that the implementer does not need to make decisions
- A plan should guide, not micromanage
- If a section feels like over-explanation, trim it

**The rinse cycle:**
- Read the draft plan. Discuss issues with the AI. Ask it to revise.
- There is no fixed number of rounds. Keep going until it feels right.
- Do not set a rule like "3 reviews max." That is too restrictive.

**Involving teammates:**
- Share the markdown file in the repository. Any teammate can open it, comment, suggest changes, or improve it directly.
- This is asynchronous — no meeting required.
- Seniors can write plans for juniors to review as a learning exercise, or vice versa.

**Core principle for all AI instructions:**
> Keep rules and guidelines loose. They should nudge the AI, not drag it. Over-specifying kills the AI's ability to reason well.

---

## Step 5 — Commit the Plan

**Once the plan is approved, commit it to version control.**

```bash
git add .ai/plans/<feature-name>/<your-git-author-name>/plan.md
git commit -m "Add plan for <feature-name>"
git push
```

**Why this is enough:**
- The plan lives in `.ai/plans/` which is a non-breaking directory — committing it does not affect any running code
- Git history is your audit trail — revisions, author, timestamps are all captured automatically
- Any teammate can pull the latest and immediately see the approved plan

**Approval is informal:**
- There is no formal sign-off tool or ticket system
- A plan is "approved" when the author or the relevant team member decides it is ready
- For collaborative plans, teammates signal readiness by making their last revision and leaving the file alone

---

## Step 6 — Pick Up and Implement the Plan

**Implementation is open and asynchronous.**

Anyone on the project can implement any committed plan. There is no hard assignment system.

**In practice, the usual patterns are:**
- Whoever created the plan typically implements it (because they know it best)
- Seniors sometimes write plans and hand them to juniors to implement, as a teaching tool
- Occasionally, a teammate's account is used to run implementation to conserve tokens on the primary account

**How to know a plan is ready to implement:**
- It is committed to the repository
- The conversation around it has gone quiet (no pending revisions)
- No explicit "hold" has been communicated

---

## Step 7 — Run Multi-Agent Implementation

**Use Claude Code's Agent Teams (experimental feature) to parallelize implementation.**

**How it works:**
- Claude Code's orchestration handles task decomposition automatically — you do not manually split the plan into sub-tasks for each agent
- The orchestrator AI reads the plan and assigns work to sub-agents on its own
- You do not need to do agile sprint planning for the AI — let it divide the work

**Scale of parallelism:**
- Running 8–15 agents simultaneously is realistic and has been done
- Your limiting factor is machine hardware: RAM and CPU
- A machine with 64GB RAM and a strong processor is enough to run this comfortably

**How to monitor:**
- Monitoring is decreasing over time as trust in the process builds
- More investment goes into the planning phase upfront, which reduces the need for babysitting during implementation
- Check in periodically rather than watching every agent constantly

**Merge conflicts:**
- These are handled manually during code review (Step 8 onward)
- Do not try to architect an automated conflict-resolution system — just handle them when they arise in the PR

---

## Quick Reference — Folder Structure

```
project-root/
  .ai/
    plans/
      <feature-name>/
        <git-author-name>/
          plan.md          # The committed plan
          notes.md         # Optional: raw conversation capture before plan
    guidelines/
      planning.md          # Your planning template and best practices
```

---

## Core Principles — Always Keep in Mind

1. **Model quality over tool loyalty.** Use whatever gives you the best model.
2. **Everything serious goes to markdown and into git.** No important decision should live only in your head or a chat window.
3. **One-sentence goal, then bullets.** Never prompt with paragraphs.
4. **Keep guidelines loose.** Nudge the AI, never drag it. Over-specifying produces worse results.
5. **Planning is where the real work happens.** The more time invested here, the less babysitting is needed during implementation.
6. **Implementation is asynchronous and open.** Anyone can pick up a committed plan.
7. **Let the orchestrator decompose.** Do not manually split tasks for multi-agent runs — the AI handles that.