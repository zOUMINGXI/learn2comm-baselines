# LEARN2COMM core code

First portable release of selected core interfaces from the Qwen3-8B-Base
research implementation. The repository root remains the baseline handoff;
this directory contains our method, not an external baseline.

## Quick start (CPU, Python 3.10+)

No third-party packages or model download are required for these interfaces.

~~~bash
cd method
python -m unittest discover -s tests -v
python -m learn2comm_core.demo
~~~

The demo uses explicitly synthetic utilities and responses. It performs no
training, host program execution, inference, or benchmark evaluation. Its numbers
are not research results.

## Included interfaces

| Module | Purpose |
| --- | --- |
| teaching.py | Two structural probes, actual receiver observations, teacher-visible g/h and verified evidence |
| practice.py | Actual construction/execution prompts, separate binary task schema, execution of a verified receiver program |
| program_extract.py | AST-based complete-program extraction, preserving referenced helpers/constants |
| preferences.py | Eligible whole-batch U2 feedback to matched message preferences, requiring verified preferred receiver support |
| pairing.py | Crossed sender/reader pair gain, sender-only gain, reader-only gain, and interaction |
| literals.py | Existing parsing, equality, component renaming, message extraction |

Source modules: teaching_packet.py, dual_practice.py, grounded_execution.py,
construct_program_extract.py, fit_coupled_sender.py, summarize_cross_pairs.py,
and shared runtime helpers. Pure functions were extracted without cluster
imports. Preference assembly and cross-pair analysis were adapted into in-memory
interfaces; fetching, fixed filesystem paths, tokenization preflight and GPU
launch code were removed.

## How this fits the full method

1. R knows g and h. E has local h and a verified student reconstruction.
2. Selected probes elicit E's actual attempts. R receives those attempts and
   verified evidence, then writes a recipient-conditioned teaching reply.
3. A candidate reply batch conditions real capability learning U1.
4. The updated capability generates programs;new collaboration supplies U2 data.
5. Host evaluation supplies a batch-level future utility. The upstream experiment
   decides task/retention eligibility. This code consumes the recorded eligibility;
   it does not invent a retention threshold.
6. Eligible candidates produce message preference pairs, each requiring an
   actual complete preferred receiver program that passed host verification.
7. Alternating sender/reader adaptation is assessed by crossed pairings.

## Release scope and integration

This is a runnable CPU core release, **not the full training pipeline**.
GPU trainers, the program executor, autonomous curriculum generation, the
U1/GEN/U2 orchestrator, checkpoints, research datasets and experiment outputs
are not included. Supply your own trusted host verifier and model/optimizer
backend. Successful extraction is not proof of program correctness.

The preference builder expects these feedback keys: status,
parent_repeat_differences, all_actual_U2_endpoints_validated, coupled_reader,
preference_pair_eligible, preference, and primary. Primary keys are parent,
theta2_teaching0, theta2_teaching1. Requests/responses carry matched IDs, sources,
prompts, actual generation markers and finish reasons. The research runtime
additionally checks adapter lineage, source disjointness and full token lengths
before training;this CPU interface does not perform those training checks.

Each pair inherits its episode's utility. Multiple pairs are not independent
learning-outcome observations or estimates of single-message causal effects.
Construction and literal execution have separate binary rewards.
Positive pairing interaction indicates compatibility, not proof of a new language.
Code canonicalization controls cover parseable AST only;prose rewrites are exploratory.

The formal backbone is Qwen/Qwen3-8B-Base at revision
49e3418fbbbca6ecbdf9608b4d22e5a407081db4, not the post-trained Qwen3-8B.
This release makes no claim about final benchmark or coevolution results.
