## ADDED Requirements

### Requirement: Manifest-based experiment runs

The runner SHALL preserve paper IDs and sample roles from the manifest and SHALL store source-locatable outputs for the selected prepared papers.

#### Scenario: Pilot manifest

- **WHEN** the runner reads the current PoC manifest
- **THEN** it processes the ten prepared papers and records the pilot role and masked PDF scope

#### Scenario: Curated manifest

- **WHEN** the runner receives a manifest for the planned corpus
- **THEN** it accepts the listed papers without a fixed count and rejects duplicate IDs and known pilot papers assigned to a holdout role

### Requirement: Comparable baselines and retrieval

The runner SHALL provide detail-level classical signals, generic full-text LLM prompting, and rubric LLM prompting over comparable BM25 and hybrid candidates.

#### Scenario: Model-free diagnostics

- **WHEN** the run executes without a generative endpoint
- **THEN** it records rule decisions and retrieval candidates without creating LLM predictions

#### Scenario: Configured generative endpoint

- **WHEN** a local generative endpoint is provided
- **THEN** the runner executes the generic and selected rubric conditions and checks supplied evidence IDs against the retrieved input

### Requirement: Controlled verification

The experiment SHALL distinguish controlled outcomes from diagnostics on real development papers.

#### Scenario: Controlled inputs

- **WHEN** the automated checks run
- **THEN** they score independent heading, limitation content, and hyperparameter search changes and report illustrative retrieval behavior

### Requirement: Independent method execution and full-document assessment

The runner SHALL allow the classical, plain LLM, each retrieval-augmented LLM variant, and the full-document rubric LLM to be run independently against the same masked input and reference schema.

#### Scenario: Select a standalone method

- **WHEN** a single method is selected
- **THEN** only that method produces predictions and only its required modules run

#### Scenario: Separate rubric from evidence selection

- **WHEN** the full-document rubric LLM is selected
- **THEN** it receives every passage from the masked document, uses the same rubric and evidence response contract as the retrieval variants, and returns validated source locations without running a ranker

#### Scenario: Rules find isolated cues

- **WHEN** the rules cannot establish coverage of the criterion from the observed cues
- **THEN** the classical assessment reports an unresolved criterion while retaining the candidate evidence
