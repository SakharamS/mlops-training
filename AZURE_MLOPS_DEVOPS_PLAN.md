# Azure MLOps — DevOps Team Ownership Plan

**Audience:** DevOps team taking over the operations layer of an MLOps platform built on Azure  
**Scope:** Oncology ML workloads (breast cancer classification); stack — scikit-learn, XGBoost, LightGBM, MLflow, FastAPI, Streamlit  
**Goal:** Integrate ML lifecycle operations into existing DevOps practices using Azure-native services

---

## 1. Context & Ownership Boundaries

MLOps sits at the intersection of Data Science and DevOps. This plan defines what the DevOps team owns and what remains with the Data Science (DS) team.

| Domain | Data Science Owns | DevOps Owns |
|--------|-------------------|-------------|
| Data | Feature engineering, data labelling | Data pipeline infra, storage, access controls |
| Training | Model architecture, hyperparameters, experiment tracking | Training compute provisioning, pipeline orchestration |
| Evaluation | Metric thresholds (AUC, sensitivity, specificity) | CI gates, automated evaluation runs |
| Registry | Model selection | Model promotion workflows, registry governance |
| Serving | Inference logic, API contract | Deployment automation, scaling, uptime |
| Monitoring | Drift thresholds, retraining triggers | Alerting infra, log aggregation, dashboards |
| Security | None | RBAC, network policy, secret management, compliance |

---

## 2. Azure Service Map

The following Azure services form the backbone of the MLOps platform. Each maps to a DevOps responsibility area.

```
┌──────────────────────────────────────────────────────────────────────┐
│                        AZURE MLOPS PLATFORM                          │
│                                                                      │
│  ┌─────────────┐   ┌──────────────┐   ┌──────────────────────────┐  │
│  │  Azure DevOps│   │ Azure ML     │   │ Azure Container Registry │  │
│  │  (CI/CD)    │──▶│ (Experiments │──▶│ (ACR)                    │  │
│  │             │   │  & Registry) │   │ Model + App Images        │  │
│  └─────────────┘   └──────────────┘   └──────────────────────────┘  │
│         │                                          │                 │
│         ▼                                          ▼                 │
│  ┌─────────────┐                     ┌──────────────────────────┐   │
│  │  Azure      │                     │ Azure Kubernetes Service  │   │
│  │  Pipelines  │                     │ (AKS) — Model Serving     │   │
│  │  (ML + App) │                     │ FastAPI / MLflow Serve    │   │
│  └─────────────┘                     └──────────────────────────┘   │
│         │                                          │                 │
│         ▼                                          ▼                 │
│  ┌─────────────┐                     ┌──────────────────────────┐   │
│  │  Azure Blob │                     │ Azure Monitor +           │   │
│  │  Storage    │                     │ Application Insights      │   │
│  │  (Data Lake)│                     │ (Drift, Latency, Errors)  │   │
│  └─────────────┘                     └──────────────────────────┘   │
│                                                                      │
│  ┌─────────────┐   ┌──────────────┐   ┌──────────────────────────┐  │
│  │  Azure Key  │   │ Azure RBAC + │   │ Microsoft Defender for   │  │
│  │  Vault      │   │ Entra ID     │   │ Cloud (Policy + Posture)  │  │
│  │  (Secrets)  │   │ (IAM)        │   │                          │  │
│  └─────────────┘   └──────────────┘   └──────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────┘
```

### Service Roles

| Azure Service | Role in MLOps |
|---------------|---------------|
| **Azure Machine Learning (AML)** | Experiment tracking (replaces local MLflow), model registry, compute clusters for training |
| **Azure DevOps Pipelines** | CI/CD for both ML pipelines and application code |
| **Azure Container Registry (ACR)** | Store Docker images for training jobs and serving containers |
| **Azure Kubernetes Service (AKS)** | Host model serving endpoints (FastAPI / MLflow serve) |
| **Azure Blob Storage / ADLS Gen2** | Data lake for raw datasets, artifacts, and model outputs |
| **Azure Key Vault** | Store secrets: DB connection strings, API keys, MLflow tracking URIs |
| **Azure Monitor + App Insights** | Unified observability: latency, error rates, prediction drift |
| **Azure Log Analytics** | Centralized log aggregation from AKS pods and AML jobs |
| **Microsoft Entra ID (AAD)** | Identity and RBAC for all resources |
| **Microsoft Defender for Cloud** | Security posture, vulnerability scanning, compliance policies |

---

## 3. High-Level Implementation Phases

### Phase 1 — Foundation & Connectivity (Weeks 1–3)

**Objective:** Establish the platform baseline before migrating any workload.

- [ ] Provision a dedicated Azure resource group for MLOps (separate from existing app infra)
- [ ] Set up Azure Machine Learning workspace linked to existing ADLS Gen2 / Blob Storage
- [ ] Configure ACR and link to AML workspace and AKS cluster
- [ ] Establish Managed Identities for all compute (avoid service principal secrets where possible)
- [ ] Import all secrets (MLflow tracking URI, storage keys, DB credentials) into Azure Key Vault
- [ ] Set up Azure DevOps project / organization for MLOps pipelines (or extend existing ADO org)
- [ ] Define RBAC roles:
  - `AzureML Data Scientist` — DS team (experiments, model submission)
  - `AzureML Compute Operator` — DevOps team (cluster management)
  - `Contributor` scoped to MLOps RG — DevOps team (deployment)
  - `Reader` — security/compliance auditors

**Deliverable:** A networked, secured Azure workspace that the existing oncology project can point to.

---

### Phase 2 — CI/CD Pipeline for ML Code (Weeks 4–6)

**Objective:** Replace manual notebook/script runs with automated, tracked pipelines.

#### 2a. Training Pipeline (Azure ML Pipelines or Azure DevOps + AML SDK)

```
Git Push (feature branch)
    │
    ▼
Azure DevOps Pipeline triggered
    ├── Lint & unit tests (pytest, flake8)
    ├── Data validation step  ──▶  src/data_validation.py
    ├── Preprocessing step    ──▶  src/data_preprocess.py
    ├── Feature engineering   ──▶  src/feature_engineering.py
    ├── Training step         ──▶  src/train.py (on AML Compute Cluster)
    │     └── Logs metrics to AML (AUC, sensitivity, specificity)
    ├── Evaluation step       ──▶  src/evaluate.py
    │     └── Gate: fail pipeline if AUC < threshold
    └── Register model        ──▶  src/register_pyfunc.py → AML Model Registry
```

- Use `experiments/model_configs.json` as pipeline parameters (logreg, rf, xgb)
- Artifacts (scaler + model pickles) stored in ADLS Gen2, not local filesystem
- MLflow tracking URI pointed to AML workspace (drop-in replacement, no code changes needed)

#### 2b. Application CI Pipeline

```
Git Push
    │
    ▼
Azure DevOps Pipeline
    ├── Build Docker image (FastAPI serving app)
    ├── Scan image with Defender / Trivy
    ├── Push to ACR
    └── Tag with Git SHA + model version
```

**Deliverable:** Every code change triggers an automated, auditable ML training run and image build.

---

### Phase 3 — Model Deployment & Serving (Weeks 7–9)

**Objective:** Replace manual `mlflow models serve` with production-grade serving on AKS.

#### Deployment Options (choose based on latency/scale requirements)

| Option | Service | Best For |
|--------|---------|----------|
| **Managed endpoint** | AML Online Endpoints | Simplest; fully managed by Azure |
| **Custom container on AKS** | AKS + FastAPI | Maximum control; aligns with existing AKS workloads |
| **Batch scoring** | AML Batch Endpoints | High-throughput offline scoring |

**Recommended for DevOps teams already running AKS:** Custom container on AKS.

#### CD Pipeline (model promotion)

```
Model registered in AML Registry (Staging)
    │
    ▼
Manual approval gate (DS lead signs off on clinical metrics)
    │
    ▼
Azure DevOps Release Pipeline
    ├── Pull model artifact from AML Registry
    ├── Bake into Docker image → push to ACR
    ├── Deploy to AKS (blue/green or canary rollout)
    ├── Smoke test: POST /predict with known sample
    └── Promote model tag: Staging → Production
```

- Blue/green deployment to allow instant rollback to previous model version
- Canary: route 10% of traffic to new model, monitor metrics, then promote
- Use Helm charts to manage AKS deployment manifests for the serving container

**Deliverable:** Zero-downtime model deployments with a DS-approved promotion gate.

---

### Phase 4 — Observability & Drift Monitoring (Weeks 10–12)

**Objective:** Operationalize `monitoring/drift_check.py` into a managed, alerting-capable system.

#### Metrics to Capture

| Category | Metrics | Tool |
|----------|---------|------|
| **Infrastructure** | CPU, memory, pod restarts, request latency, error rate | Azure Monitor + AKS |
| **Model performance** | AUC, precision, recall (requires ground truth feedback loop) | AML + Log Analytics |
| **Data drift** | Feature distribution shift vs. training baseline | AML Data Drift Monitor |
| **Prediction drift** | Output distribution shift over time | Custom + App Insights |

#### Implementation

- Enable **AML Dataset Monitor** on the production inference dataset — integrates directly with `drift_check.py` logic
- Emit structured prediction logs from FastAPI app → App Insights (include feature values + prediction + model version)
- Create Azure Monitor **alert rules**:
  - Latency P99 > 500ms → PagerDuty / Teams notification
  - Data drift score > threshold → trigger retraining pipeline
  - Model error rate spike → rollback alert
- Build Azure Managed Grafana dashboard (or use AML Studio built-in dashboards) for DS + DevOps shared visibility

#### Retraining Trigger

```
Azure Monitor Alert (drift threshold exceeded)
    │
    ▼
Azure Logic App / Event Grid webhook
    │
    ▼
Trigger Azure DevOps Pipeline (Phase 2 training pipeline)
    │
    ▼
New model candidate → DS review → promotion gate
```

**Deliverable:** Automated alerting on drift with a traceable, auditable retraining loop.

---

### Phase 5 — Governance, Security & Compliance (Ongoing)

**Objective:** Meet healthcare IT regulatory requirements (HIPAA, GDPR, internal policy).

#### Security Controls

- **Network:** Deploy AML workspace and AKS in a VNet; disable public endpoints; use Private Link
- **Data:** Enable encryption at rest (Azure-managed keys or CMK) on ADLS Gen2 and AML
- **Secrets:** Zero hardcoded credentials — all secrets via Key Vault references in pipeline YAML
- **Images:** Enforce ACR image signing; block unsigned images in AKS via Azure Policy
- **Access:** Just-in-time (JIT) access for production environments via Entra ID PIM

#### Model Governance

- Every model in AML Registry must have:
  - Training data lineage (dataset version + hash)
  - Evaluation report (AUC, sensitivity, specificity, confusion matrix)
  - Approver name and approval timestamp (from ADO release approval gate)
  - SHAP explainability artifact (from `shap` library already in requirements)
- Model versions tagged with environment: `dev`, `staging`, `production`
- Audit log of all promotions retained for ≥ 3 years (Azure Monitor log retention policy)

#### Compliance Checklist

- [ ] PHI/PII data never leaves approved Azure regions (use Azure Policy to enforce)
- [ ] All training runs logged and reproducible (AML experiment tracking + dataset versioning)
- [ ] Model predictions logged with model version for post-hoc audit
- [ ] Penetration testing on serving endpoints before go-live
- [ ] Disaster recovery plan: RTO/RPO defined for model serving endpoints

---

## 4. DevOps Team Operating Model

### Runbooks to Create

| Runbook | Trigger | Owner |
|---------|---------|-------|
| Deploy new model version | DS team requests promotion | DevOps |
| Roll back model deployment | Alert / DS request | DevOps |
| Scale AKS serving pods | Load spike | DevOps (automated via HPA) |
| Trigger retraining pipeline | Drift alert | DevOps |
| Rotate Key Vault secrets | 90-day rotation policy | DevOps |
| Add new model experiment config | DS request | DS (PR reviewed by DevOps) |

### On-Call & Incident Response

- Model serving is treated the same as any other production API — SLO-backed, on-call rotation covers it
- Define `mlops` service in your incident management tool (PagerDuty / Opsgenie)
- Severity levels:
  - **P1:** Serving endpoint down / returning 5xx
  - **P2:** Latency degradation > SLO
  - **P3:** Drift alert triggered (not yet impacting users)
  - **P4:** Training pipeline failed (no production impact yet)

### Repository & Branch Strategy

```
main
 └── develop
      ├── feature/data-pipeline-*    (DS + DevOps joint)
      ├── feature/serving-*          (DevOps)
      └── feature/monitoring-*       (DevOps)
```

- All changes to infrastructure-as-code (Bicep / Terraform for Azure resources) go through PR review
- ML code changes (src/) require DS lead + DevOps review before merge to main
- Pipeline YAML changes require DevOps lead approval

---

## 5. Tooling Summary

| Category | Tool | Notes |
|----------|------|-------|
| Experiment tracking | Azure ML (MLflow-compatible) | Drop-in for existing MLflow usage |
| Model registry | AML Model Registry | Replace local MLflow registry |
| CI/CD | Azure DevOps Pipelines | YAML-based, version-controlled |
| Container registry | Azure Container Registry | Geo-replicated for HA |
| Serving | AKS + FastAPI (existing app/) | Helm-managed |
| Secrets | Azure Key Vault | Referenced in pipeline YAML |
| Monitoring | Azure Monitor + App Insights | Custom metrics via OpenTelemetry |
| Drift detection | AML Dataset Monitor | Wraps existing drift_check.py logic |
| IaC | Bicep or Terraform (AzureRM) | Provision all Azure resources |
| Dashboards | Azure Managed Grafana | Shared DS + DevOps view |

---

## 6. Success Metrics (6-Month Target)

| Metric | Target |
|--------|--------|
| Training pipeline fully automated | 100% of model experiments via CI |
| Deployment lead time | < 2 hours from DS approval to production |
| Mean time to detect drift | < 24 hours |
| Mean time to roll back | < 15 minutes |
| Model deployment downtime | < 0.1% per month |
| Secrets in code / repos | Zero |
| Models in production without approval record | Zero |

---

## 7. Immediate Next Steps (Week 1)

1. **Kickoff meeting** — DevOps lead + DS lead + Security: align on RBAC model and data classification
2. **Audit existing Azure services** — inventory what's already provisioned; identify gaps vs. this plan
3. **AML workspace provisioning** — create workspace, link to existing storage, configure compute cluster
4. **Migrate MLflow tracking URI** — point existing `src/train.py` to AML workspace (one env var change)
5. **Create ADO pipeline skeleton** — stub out the training CI pipeline; wire up linting and unit tests first
6. **Define model promotion SLA** — agree with DS team on how long clinical metric review takes before promotion

---

*Document owner: DevOps Team*  
*Last updated: 2026-06-30*  
*Review cadence: Quarterly*
