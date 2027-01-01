# MLOps Experiment Tracking and Drift Monitoring

Reproducible machine learning pipelines separate experimentation, model registration, deployment, and post-deployment monitoring. MLflow provides three core primitives: Tracking (logging parameters, metrics, artifacts, and git commits per run), Model Registry (versioning candidate models with stage transitions such as Staging, Production, and Archived), and Models packaging for repeatable serving containers.

Once a model serves live traffic, accuracy can decay silently even when API latency and HTTP 200 rates look healthy. Two primary shifts cause degradation: data drift (covariate shift), where the input feature distribution P(X) changes over time, and concept drift, where the conditional relationship P(Y|X) changes because user behavior or external conditions shifted.

Statistical monitoring tools like Evidently AI quantify data drift without waiting for delayed ground-truth labels. For continuous numerical features, the Population Stability Index (PSI) compares binned baseline and current distributions: PSI below 0.10 indicates negligible shift, 0.10 to 0.25 indicates moderate shift worth inspecting, and above 0.25 indicates significant drift requiring investigation or retraining. The two-sample Kolmogorov-Smirnov (KS) test measures the maximum distance between empirical cumulative distribution functions, while Jensen-Shannon distance handles bounded symmetric comparisons across categorical or probability distributions.

Automated retraining pipelines must guard against alert fatigue and cascading regressions. Trigger rules combine drift thresholds with minimum sample sizes and sustained window checks (for example, drift detected across two consecutive hourly windows). Before promoting a retrained candidate, CI/CD evaluation gates compare it against the current production baseline on held-out slice metrics, latency p95, and memory limits.

Rollback readiness is mandatory for safe ML releases. Serving deployments keep the previous production image tag and model version pinned so traffic can revert in under a minute if error rates, p95 latency, or prediction distribution alerts spike.
