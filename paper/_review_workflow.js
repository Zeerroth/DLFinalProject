export const meta = {
  name: 'verify-credit-default-paper',
  description: 'Adversarially verify the assembled paper against the verified facts sheet across 4 independent lenses',
  phases: [{ title: 'Verify', detail: '4 reviewers: numeric fidelity, consistency, overclaiming, asset refs' }],
}

const PAPER = 'C:/Users/ekrem/Desktop/Ders/deeplearning/proje/paper/paper.md'
const FACTS = 'C:/Users/ekrem/Desktop/Ders/deeplearning/proje/paper/_facts.md'
const FIGDIR = 'C:/Users/ekrem/Desktop/Ders/deeplearning/proje/figures'
const TBLDIR = 'C:/Users/ekrem/Desktop/Ders/deeplearning/proje/results/tables'

const SCHEMA = {
  type: 'object', additionalProperties: false, required: ['issues'],
  properties: {
    issues: {
      type: 'array',
      items: {
        type: 'object', additionalProperties: false,
        required: ['severity', 'location', 'problem', 'fix'],
        properties: {
          severity: { type: 'string', enum: ['critical', 'major', 'minor'] },
          location: { type: 'string', description: 'section/line/quote where the issue is' },
          problem: { type: 'string' },
          fix: { type: 'string', description: 'concrete correction' },
        },
      },
    },
  },
}

const COMMON = `The paper file is ${PAPER}. The VERIFIED ground-truth numbers are in ${FACTS}.
Read both with the Read tool. Report ONLY real issues; if a thing is correct, do not invent problems.
Return an issues array (possibly empty). Be precise: quote the exact offending text and give the corrected text.`

const REVIEWERS = [
  { key: 'numeric', phase: 'Verify', prompt:
    `You are a fact-checker. ${COMMON}
Check EVERY numeric claim in paper.md (metrics, counts, percentages, thresholds, costs, importances, gains) against ${FACTS}.
Flag any number that does not match the facts sheet, any mislabeled model/feature-set, any rounded value that contradicts the source. severity=critical if a headline result is wrong, major if a secondary number is wrong, minor if only rounding/precision.` },
  { key: 'consistency', phase: 'Verify', prompt:
    `You are a consistency reviewer. ${COMMON}
Find INTERNAL contradictions between sections (e.g., a model called best in one section and not another without explanation), terminology drift (model-name variants), duplicated passages, or claims in the abstract not supported by the body. Flag mismatches between prose and the embedded tables.` },
  { key: 'claims', phase: 'Verify', prompt:
    `You are a skeptical methodology reviewer. ${COMMON}
Flag OVERCLAIMING or unsupported statements: causal language unsupported by the data, generalisation beyond one dataset/relative-cost setting, production/regulatory readiness claims, or conclusions stronger than the evidence. Also flag any leakage/methodology misstatement (thresholds must be tuned on validation, applied once to test; preprocessing fit on train only).` },
  { key: 'assets', phase: 'Verify', prompt:
    `You are a reference/asset checker. ${COMMON}
List the PNG files in ${FIGDIR} (use Bash: ls, or Glob) and the table files in ${TBLDIR}. Then verify every image embed ![..](../figures/XXX.png) in paper.md points to a file that EXISTS, every "Figure N" and "Table N" reference is coherent, and every embedded markdown table is well-formed. Flag broken image paths, references to missing figures/tables, or malformed tables.` },
]

phase('Verify')
const reviews = await parallel(REVIEWERS.map(r => () =>
  agent(r.prompt, { label: `review:${r.key}`, phase: r.phase, schema: SCHEMA })
    .then(res => ({ reviewer: r.key, issues: res.issues || [] }))
))

const all = reviews.filter(Boolean)
const flat = all.flatMap(r => r.issues.map(i => ({ ...i, reviewer: r.reviewer })))
log(`reviewers: ${all.length}; total issues: ${flat.length} ` +
    `(critical ${flat.filter(i => i.severity === 'critical').length}, ` +
    `major ${flat.filter(i => i.severity === 'major').length}, ` +
    `minor ${flat.filter(i => i.severity === 'minor').length})`)
return { byReviewer: all, issues: flat }
