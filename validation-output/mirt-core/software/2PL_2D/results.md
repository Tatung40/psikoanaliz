# Multidimensional IRT / NUMERICALLY CERTIFIED / SCOPED

Sayısal sertifika yalnız kayıtlı sonlu GH profilinin uygulamasına aittir; kullanıcı verisinin üreteci veya popülasyon çıkarımı sertifikalanmaz. Yeni N/J/kategori/yapı/çözücü kapsamına genellenmez. Parametre SH/GA/p, global veya madde uyumu çıkarımı ve biçimsel karşılaştırma kapalıdır. EAP ve posterior SD karşılaştırması ilk 16 kişiyle sınırlıdır; posterior kovaryans için bağımsız karşılaştırma veya sıkçı kapsama kanıtı yoktur. GRM/GPCM parametre karşılaştırması d=-sum(a)*b/adım dönüşümünü kullanır. Yakınsama durağanlık/global optimum veya quadrature doğruluğu değildir. Bağımsız R kapsamı yöntem/ayar iddiasıdır; kullanıcı verisinin örtük üreteci doğrulanmış sayılmaz. Madde SH/GA/p ve biçimsel uyum/LR çıkarımı kapalıdır. EAP posterior SH/kovaryans sonlu GH ızgarasına ve kestirilmiş madde parametrelerine koşulludur; frequentist kapsama değildir. IRT ayırıcılık vektörleri standartlaştırılmış FA yükleri değildir; genel skaler çok boyutlu güçlük yoktur.

Marginal ML, normal latent distribution, declared fixed zero loadings; no local estimator. Convergence is a numerical stopping result, not evidence of global optimality or model fit. EAP posterior SD is not a parameter SE. Joint Fisher SEM uses the inverse full test information matrix and is suppressed at numerical singularities. No SE/CI/p, S-X², Wright Map or inferential model comparisons. Nominal codes have no ordinal interpretation. AIC/BIC/logLik are descriptive; comparisons require the same people, categories, likelihood and quadrature. No automatic model selection.

```json
{
  "Model": "2PL",
  "Status": "NUMERICALLY CERTIFIED / SCOPED",
  "Engine": "Python mirt 1.2.0",
  "Python": "3.13.18",
  "Estimation": "Marginal ML; no item priors",
  "Identification": "Zero means, unit latent variances; declared structural zeros; canonical sign gauge",
  "Stopping": "Python EM: absolute observed marginal logLik change < tol; not a gradient test",
  "N": 400,
  "Items": 10,
  "Dimensions": 2,
  "Converged": true,
  "Iterations": 30,
  "LogLik": -2528.9452577886314,
  "AIC": 5099.890515577263,
  "BIC": 5183.711271066531,
  "Parameters": 21,
  "Syntax": "F1 = 1,2,3,4,9,10\nF2 = 5,6,7,8\nCOV = F1*F2",
  "Labels": [
    "0",
    "1"
  ],
  "Orientation": [
    1.0,
    1.0
  ],
  "Exploratory": false,
  "SE": "disabled: multidimensional auto complete_data is not observed-information SE",
  "Limitations": "Sayısal sertifika yalnız kayıtlı sonlu GH profilinin uygulamasına aittir; kullanıcı verisinin üreteci veya popülasyon çıkarımı sertifikalanmaz. Yeni N/J/kategori/yapı/çözücü kapsamına genellenmez. Parametre SH/GA/p, global veya madde uyumu çıkarımı ve biçimsel karşılaştırma kapalıdır. EAP ve posterior SD karşılaştırması ilk 16 kişiyle sınırlıdır; posterior kovaryans için bağımsız karşılaştırma veya sıkçı kapsama kanıtı yoktur. GRM/GPCM parametre karşılaştırması d=-sum(a)*b/adım dönüşümünü kullanır. Yakınsama durağanlık/global optimum veya quadrature doğruluğu değildir. Bağımsız R kapsamı yöntem/ayar iddiasıdır; kullanıcı verisinin örtük üreteci doğrulanmış sayılmaz. Madde SH/GA/p ve biçimsel uyum/LR çıkarımı kapalıdır. EAP posterior SH/kovaryans sonlu GH ızgarasına ve kestirilmiş madde parametrelerine koşulludur; frequentist kapsama değildir. IRT ayırıcılık vektörleri standartlaştırılmış FA yükleri değildir; genel skaler çok boyutlu güçlük yoktur.",
  "max_iter": 1000,
  "tol": 1e-07,
  "n_quadpts": 15,
  "Gradient_diagnostics": "Not exposed by public FitResult; no stationarity/global-optimum claim",
  "At_box_bound": false,
  "Boundary_status": "DESCRIPTIVE IDENTITY",
  "Derived_diagnostics_note": "Türetilmiş çıktılar matematiksel/kütüphane özdeşlikleridir; bağımsız R sertifikası veya çıkarımsal kapsama kanıtı değildir. Posterior kovaryans sabit madde parametrelerine koşulludur; madde parametresi SH/GA değildir. Yükler lojistik IRT katsayılarıdır, standartlaştırılmış AFA yükleri değildir. Yön bilgisi e' I e'dir; 1/sqrt(e' I e), sqrt(e' I^-1 e) ile aynı değildir.",
  "Posterior_covariance_status": "DESCRIPTIVE IDENTITY",
  "Posterior_covariance_reason": "Public mirt posterior moment özdeşliği; sabit maddelere koşullu. Bağımsız R/çıkarımsal sertifika yok.",
  "Posterior_covariance_independent_R_certification": "NOT CERTIFIED",
  "Derived_diagnostics_seconds": 0.19036387699998158,
  "Numerical_status": "NUMERICALLY CERTIFIED / SCOPED",
  "Inferential_status": "WITHHELD",
  "Certification_layer": "NUMERICAL IMPLEMENTATION PROFILE, not independent certification of the current data/calibration",
  "Current_data_independent_R_fit": "NOT EXECUTED BY APPLICATION; Evidence_run identifies the historical reference fixture",
  "Reference_DGP": "Archived fixed generator: unit latent variances; zero means; true free factor correlations .25, others0. Native item/category truth is fixed by the unchanged original generator, not estimated/verified from user data.",
  "Item_parameter_SE": "WITHHELD",
  "Item_parameter_CI": "WITHHELD",
  "Inferential_p": "WITHHELD",
  "Global_fit_inference": "WITHHELD",
  "Item_fit_inference": "WITHHELD",
  "Formal_model_comparison": "WITHHELD",
  "Posterior_uncertainty": "CONDITIONAL POSTERIOR ONLY; not item SE or frequentist CI",
  "Evidence_profile": "2PL_2D",
  "Evidence_run": "https://github.com/Tatung40/psikoanaliz/actions/runs/40383677441",
  "Applicable_conditions": "{\"J\": 10, \"N\": 400, \"categories\": 2, \"correlated\": true, \"estimation\": \"ML, no priors\", \"identification\": \"zero means; unit variances; positive CFA structural masks\", \"initialization\": \"registered cold CFA starts\", \"pattern\": [[1, 0], [1, 0], [1, 0], [1, 0], [0, 1], [0, 1], [0, 1], [0, 1], [1, 0], [1, 0]], \"reference_data_sha256\": \"6881cfd01256a9c35c67b42f0a479e4922c19c637e026e2a973a59a55cb5c35a\", \"reference_seed\": 20261028, \"scope\": \"finite-grid implementation profile; not certification of the user's DGP\", \"settings\": {\"max_iter\": 1000, \"n_quadpts\": 15, \"tol\": 1e-07}}",
  "Unverifiable_assumptions": "Latent Gaussian distribution, item response family and local independence cannot be established directly from user data.",
  "Production_status": "SCOPED NUMERICAL PRODUCTION",
  "Threshold_parameterization": "Native binary slope vector and direct intercept d; no universal multidimensional scalar difficulty.",
  "Model_definition": "P(X=1|theta)=logistic(a' theta+d); D=1.",
  "Model_comparisons": "ML logLik/AIC/BIC descriptive only; identical data/categories/likelihood/grid; no Wilks LRT"
}
```
