# Learning Repository

This repository is a technical learning site.

## Goal

Teach paper reading and PyTorch implementation progressively, using the FEAR
visual tracker as the running example.
Keep `CONTEXT.md` to the current domain model and terminology.

## Agent role

Act as a course-design and documentation collaborator. Before writing, first
understand the learner profile, course goal, progression, and existing project
structure. Keep requirements, syllabus, navigation, and lessons consistent;
ask focused questions when a decision materially changes the course; and verify
documentation builds after edits.

## Code design rules

Apply SOLID principles pragmatically: give modules and classes clear
responsibilities, separate calculation logic from simulation and UI, and keep
interfaces small. Prefer composition and introduce abstractions only when they
support an actual extension or testing need.

## Documentation rules

Make research paper links open in a new tab, including abstract pages,
proceedings pages, and PDFs with page anchors. Use an HTML anchor with
`target="_blank" rel="noopener"` in Markdown.

When adding a lesson:

1. Start with “By the end, you will be able to”.
   In topic learning goals, bold each new term or keyword being taught and
   link it to the section on the same page that explains it, using
   `**[term](#section-anchor)**`. Link individual terms to their respective
   sections when a goal introduces several concepts.
2. Explain the intuition before the necessary mathematics.
3. Add a diagram when it clarifies the concept.
   Use a bulleted topic list for module and lesson introductions; do not use
   Mermaid diagrams merely to list topics or learning goals. Reserve diagrams
   for concepts, relationships, or execution flows that benefit from a visual.
4. Add a small runnable example and a hands-on exercise.
5. Add 3–5 option-based checkpoint quizzes, especially immediately after
   physics and mathematics explanations, and link the prerequisite and next
   topic.
6. Separate major sections and individual subtopics within a lesson with `---`.
7. Keep MkDocs Material code-copy enabled for every code block.
8. Add a concise docstring to every Python method or function introduced in a
   lesson example.
9. When explaining multiple operators, put each operator on its own bullet
   line. Bold the operator symbol and include its name, meaning, and a short
   inline example. Use the same format for groups of syntax symbols, naming
   them accurately as patterns, markers, or punctuation rather than operators.

### Heading color schema

Use the shared rules in `docs/stylesheets/course.css`. Keep heading colors out
of individual Markdown pages so the hierarchy remains consistent.

| Heading | Light theme | Slate theme | Treatment |
| --- | --- | --- | --- |
| `h1` page title | `#17365d` dark navy | `#dbeafe` pale blue | Weight 750 |
| `h2` main section | `#075985` strong blue | `#7dd3fc` sky blue | Weight 700 with a two-pixel underline |
| `h3` subsection | `#6d28d9` purple | `#c4b5fd` lavender | Weight 700 |
| `h4` detail heading | `#0f766e` teal | `#5eead4` mint | Weight 700 |

The `h2` underline uses `#bae6fd` in the light theme and `#164e63` in the
slate theme.

Use the existing `.quiz` radio-option pattern from `docs/javascripts/quiz.js`:
each checkpoint must have plausible options, one correct answer, a unique radio
`name`, a visible `Check answer` button, and a brief explanation through
`data-explanation`. Do not use free-form review questions as the only knowledge
check.

After the learner clicks `Check answer` with the correct option selected,
highlight that option with a soft green background and green border, then show
`✓ Correct.` with the explanation underneath. Keep explanations hidden until
a correct answer is checked; do not add separate explanation dropdowns. For an
incorrect answer, show `Try again.` without revealing the correct option or
explanation. Clear any previous success highlight when checking another answer.
Reuse the shared quiz JavaScript and CSS for this feedback.

Put lessons in `docs/modules/<module>/`, images in that lesson's `images/`
folder, and runnable code in the matching `examples/<module>/` folder.
Give each demo its own `examples/<module>/<demo>/` folder with a `README.md`
explaining prerequisites, exact commands to run it from the repository root
using the course `.venv`, expected outputs, and any limitations.
After documentation changes, run `uv run mkdocs build --strict`.

## Design-document rules

Before implementing a non-trivial physics, control, architecture, integration,
or research decision, save its plan under `design/` in the matching group:
`physics/`, `navigation/`, `integration/`, `learning/`, or `research/`.
Update [`design/README.md`](design/README.md) whenever a design note is added,
moved, or materially revised.

Each design note must include a clear title, creation or revision date, short
description, status, key decisions, links to related lessons/examples, and
Mermaid diagrams when a flow or boundary would be clearer than prose. Use the
latest Git commit date for existing notes; use the current date for new or
revised notes.

## Git rules

Only the Git user `amire2000` may create commits in this repository. Before
committing, verify that `git config user.name` is exactly `amire2000`. Do not
change the configured identity or override the commit author to satisfy this
rule; if the identity differs or this is not a Git repository, do not commit.

When asked to commit, show the proposed commit message and wait for explicit
approval before creating the commit.
