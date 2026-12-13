# Lesson spec — common lesson rules

> Assigned copy of the parent spec (`../spec/lesson-spec.md`) @
> Version 1.4 (2026-11-27). Shapes assigned to this repo:
> default-6-phase, task-cycle — in `lesson-spec-shapes/`. Do not edit
> here; change the parent, then re-assign.

Version: 1.4 (2026-11-27)

This file holds the **common lesson rules**: the rules that apply to
every lesson, whatever its shape. The **shape rules** — one file per
lesson shape, assigned alongside this file — hold each shape's timetable
and phase requirements. Together they are the lesson spec: the author
writes lessons to it; the reviewer checks lessons against it.

## Scope

Communicative language lessons centered on **speaking**. Reading appears
as input where a shape requires it. Listening and writing are outside
the scope of spec version 1 — unresearched; add only with evidence.

## Lesson variables

Target language · translation language · CEFR level (A1–C2) · topic ·
class size · date code (YYMMDD). Topic, languages, and level are never
defaulted. Recurring values live in the group repo's
`lesson-defaults.json`, which also records the spec version and the
shapes assigned to the repo.

## Common pedagogical rules

1. **60 minutes, no break.** Timings are justified by task demands and
   variety — never by attention-span claims.
2. **Every shape ends with a final feedback phase**: delayed error
   correction and wrap-up.
3. **Every lesson contains one second attempt** at its main task — in
   class or as homework; the shape rules say which.
4. **Learner support fades with level**: mandatory and heavy at A1–A2,
   supportive at B1–B2, optional at C1–C2.
5. **Translation-language prominence fades with level**: full glossary
   at A1–A2, decreasing at B1–B2, selective use (false friends,
   register) at C1–C2.

## Shape selection

Level owns the shape. Variety across lessons is desirable: where a band
has two eligible shapes, choose per topic to counter monotony.

| Level band | Eligible shapes |
|---|---|
| A1–A2 | presentation-first |
| B1–B2 | 6-phase default · task cycle |
| C1–C2 | debate |

- The target language changes nothing structural.
- Specialty is a **content variable**, never a shape selector: it
  changes topic, register, and task inventory — not the shape.
- The lesson design names its shape and follows that shape's rules
  file.

## Common document rules

### The lesson pack

Two print documents, from one format-neutral **lesson design** written
first: `plan.md` (teacher-facing) and `materials.md` (student-facing).
The pack realizes the design; it never alters it — conflicts escalate
back to the design, never silently edited.

- Folder: `lessons/[YYMMDD]_[LEVEL]_[LANG]_[Topic]/`
- LEVEL = CEFR code (B1); LANG = two-letter uppercase code (EN);
  Topic = slug, words joined by underscores.
- Document titles (H1) start with the `[YYMMDD]_` prefix.
- H2 headings = the selected shape's phase titles, in shape order,
  rendered in the target language and **identical across both
  documents**. The shape rules file fixes the phases and their order;
  its English titles are the canonical reference.
- Writing styles: the plan is terse, executive shorthand; the materials
  are calibrated precisely to the CEFR level.
- Document languages: the materials use the target language and the
  translation language only — headings, instructions, notes, exercise
  items (learners cannot be assumed to read any other language).
  Source titles and quoted material stay in their own language.
  Target-language sources are preferred; the appendix describes each
  source's content in the target language. The plan is written in the
  target language. The design is internal — language unrestricted.
  `CARD` / `ROLE CARD` markers are print-pipeline tokens, not learner
  text.
- Markdown: pipe tables; one delimited block per cut-out card; plain
  syntax so a future docx conversion is trivial. Card delimiters are
  `---` rules with a blank line before and after every delimiter — a
  delimiter touching content is parsed as YAML metadata and breaks
  the docx conversion.

### Teacher plan contents

Objectives · master timetable table (columns: Time, Phase, Focus,
Interaction format) · phase-by-phase procedures (concise teacher
instructions for managing each phase) · classroom management and
differentiation notes.

### Student materials contents

Open with the vocabulary table; then one section per phase, content per
the shape rules; end with the content sources appendix (below).

### Fixed numbers (all shapes)

- Vocabulary table: A1–A2 = 10 · B1–B2 = 15 · C1–C2 = 12 terms, each
  with part of speech and translation into the translation language.
- Warm-up: 3 discussion questions linking personal experience to the
  topic.
- Role profiles = class size.
- `materials.md` ends with `## Appendix: Content Sources` — "Used in
  this lesson": every non-invented factual claim mapped to source
  name, full URL, and access date; invented teaching devices labeled
  INVENTED. The appendix lists only sources actually used, and never
  references the repository or its knowledge_base — the full
  consultation record lives in the design's content-source section. A
  single shared access date may be stated once when identical for all
  sources.

### Classes of three

- Free-practice tasks are designed for the trio; pair work rotates the
  third learner into monitor or reporter roles rather than benching
  them.
- The teacher is timekeeper, monitor, and error collector — never a
  role-play role. Information gaps stay learner-to-learner.

### Goals and success criteria

- The lesson design states objectives as **can-do abilities**, each
  mapped to the phase where it is achieved.
- "The lesson worked" = a simulated student at the CEFR level can reach
  every objective (reviewer walkthrough), and the review finds no
  A-severity or B-severity findings.

### Homework

- The second attempt, where the shape assigns it as homework, plus
  optional vocabulary consolidation. Nothing else is required.

### Sourcing order for facts

1. The group repo's `knowledge_base/`
2. Web search — prefer reputable sources; record every URL with access
   date
3. Only if both lack material: invention, always labeled INVENTED,
   never presented as sourced.

## Versioning

Every file in the spec set carries a `Version:` header. Bumping a
version is a rule change and is a git commit on the canonical files in
the parent repo's `spec/`; a decision's rationale lives in the parent
repo's `docs/adr/`. Each lesson design records the spec version
it was written to (Metadata row: Spec version).
