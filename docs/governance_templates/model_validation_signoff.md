# Independent model validation opinion

**Validation record ID:** [unique ID]  
**Model ID / version:** [inventory ID and immutable version]  
**Source commit / artifact / manifest hashes:** [exact digests]  
**Validation report revision:** [link and SHA-256]  
**Validation scope:** Initial / Partial change revalidation / Full revalidation / Periodic targeted review  
**Validation dates:** [start and completion, UTC]  
**Validator(s) / competence:** [actual names, role and relevant experience]  
**Independence / conflict statement:** [relationship to development, prior work, constraints and mitigation]

> This record is a validation opinion. It is not, by itself, a model-use, deployment, calibration, threshold or final-test approval.

## 1. Scope and evidence boundary

**Intended use assessed:** [purpose, population, legal entity/product if applicable, decision influence]  
**Model/version assessed:** [exact identifier]  
**Data and partition scope:** [source, date, population, train/validation/test boundary]  
**Tests performed:** [methods, code revision, environment, sample size and evidence links]  
**Tests not performed:** [why, impact and follow-up]  
**Final-test access:** Not used / Authorized one-time use (link exact approval)  
**Evidence carried forward from a prior version:** [items and reason still valid]

## 2. Validation results

| Dimension | Work performed / evidence | Result | Limitation / finding ID |
|---|---|---|---|
| Purpose, conceptual soundness and assumptions | | | |
| Data quality, lineage and representativeness | | | |
| Feature/preprocessing correctness and leakage | | | |
| Implementation and artifact reproducibility | | | |
| Outcomes, discrimination and uncertainty | | | |
| Calibration and probability reliability | | | |
| Subgroup / decision outcome analysis | | | |
| Stability, sensitivity and benchmark challenge | | | |
| Serving, access, security and fallback | | | |
| Monitoring design and threshold methodology | | | |
| Documentation and inventory completeness | | | |

**Material deviations from the validation plan:** [details and approved scope changes]  
**Finding summary:** [IDs, severity rationale, owners, due dates and closure criteria]  
**Residual model risk:** [what remains, impact and evidence limitations]

## 3. Validation opinion

Select one and explain:
- [ ] Satisfactory within the defined scope and limitations
- [ ] Satisfactory with conditions / restrictions
- [ ] Unsatisfactory
- [ ] Insufficient evidence to conclude

**Opinion and rationale:** [be explicit about what the opinion does not cover]  
**Required conditions / restrictions:** [exact model version, permitted use and expiry]  
**Required remediation / revalidation:** [scope, owner and trigger]  
**Unresolved disagreement:** [separate validator and developer/owner views]

## 4. Validation record and independence

**Validator attestation:** [actual reviewer statement]  
**Name / role / date:** [complete only by the actual person]  
**Evidence archive / access path:** [durable and access-controlled]  
**Report SHA-256:** [digest]

## 5. Separate use approval (must be completed elsewhere)

**Authorized use decision record:** [link or “Not granted”]  
**Decision-maker and delegated authority:** [actual person and evidence]  
**Model-use state:** Not approved / Approved with restrictions / Approved / Suspended  
**Effective date, conditions and review trigger:** [exact scope]

A blank use-approval section means no authorization. Validation must not approve its own work or infer approval from a passing test.
