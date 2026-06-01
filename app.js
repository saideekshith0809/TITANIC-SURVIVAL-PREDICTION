// App State variables
let modelAssets = null;
let passengerSample = null;
let activeClassifier = 'rf'; // 'rf', 'lr', 'dt', 'svm', 'ensemble'
let activeTab = 'dashboard';
let currentPage = 1;
const rowsPerPage = 10;
let filteredPassengers = [];
let explorerPagination = { total: 0, totalPages: 1 };
let apiAvailable = false;
let lastPredictionRawX = null;
let lastPredictionProb = 0;
let currentCharts = {};
let curveType = 'roc'; // 'roc' or 'pr'
let isAdminLoggedIn = false;
let logPollInterval = null;
const API_BASE = '';

// Features list in order of training
const featureNames = [
  'pclass', 'sex', 'age', 'sibsp', 'parch', 'fare', 'embarked',
  'family_size', 'is_alone', 'title', 'has_cabin', 'deck',
  'fare_per_person', 'age_group', 'ticket_group_size', 'family_type'
];

// Initialize App
document.addEventListener('DOMContentLoaded', () => {
  setupNavigation();
  loadAssets();
  setupDragAndDrop();
  checkAdminSession();
});

// ── 1. NAVIGATION & TABS ───────────────────────────────────────────────────
function setupNavigation() {
  const navItems = document.querySelectorAll('.nav-item');
  const panels = document.querySelectorAll('.tab-panel');
  const pageTitle = document.getElementById('pageTitleText');
  const pageSubtitle = document.getElementById('pageSubtitleText');

  navItems.forEach(item => {
    item.addEventListener('click', () => {
      // Remove active class from all nav items and panels
      navItems.forEach(n => n.classList.remove('active'));
      panels.forEach(p => p.classList.remove('active'));

      // Set active
      item.classList.add('active');
      const tabId = item.getAttribute('data-tab');
      activeTab = tabId;
      document.getElementById(`${tabId}Panel`).classList.add('active');

      // Update titles
      if (tabId === 'dashboard') {
        pageTitle.innerText = "Analytics Dashboard";
        pageSubtitle.innerText = "Explore Titanic historical survival statistics and predictive modeling";
        renderDashboardCharts();
      } else if (tabId === 'predictor') {
        pageTitle.innerText = "Survival Predictor";
        pageSubtitle.innerText = "Compute individual passenger survival probabilities using machine learning";
        computePrediction();
      } else if (tabId === 'explorer') {
        pageTitle.innerText = "Passenger Explorer";
        pageSubtitle.innerText = "Search, filter, and inspect historical passengers from the Titanic";
        currentPage = 1;
        if (apiAvailable) fetchExplorerPassengers();
        else renderExplorerTable();
      } else if (tabId === 'batch') {
        pageTitle.innerText = "Batch Predictor";
        pageSubtitle.innerText = "Run model inference on custom passenger lists in CSV format";
      } else if (tabId === 'modellab') {
        pageTitle.innerText = "Model Lab";
        pageSubtitle.innerText = "Compare ML models, view classification reports, and analyze feature importance";
        renderModelComparisonTable();
        renderClassificationReport();
        renderModelLabImportanceChart();
      } else if (tabId === 'reports') {
        pageTitle.innerText = "Report Generation";
        pageSubtitle.innerText = "Export CSV, PDF reports, and visualization snapshots";
      } else if (tabId === 'modules') {
        pageTitle.innerText = "System Modules";
        pageSubtitle.innerText = "Overview of all project modules in the Titanic Survival Prediction pipeline";
        renderSystemModules();
      } else if (tabId === 'admin') {
        pageTitle.innerText = "Administration Portal";
        pageSubtitle.innerText = "Manage datasets, model training configuration, and backups";
        if (isAdminLoggedIn) {
          fetchTrainingLogs();
        }
      }
    });
  });
}

// ── 2. LOAD ASSETS & API ───────────────────────────────────────────────────
async function loadAssets() {
  try {
    const assetsResponse = await fetch('model_assets.json');
    if (!assetsResponse.ok) throw new Error("Failed to load model assets");
    modelAssets = await assetsResponse.json();

    // Check header model select synchronicity
    const selector = document.getElementById('classifierSelect');
    if (selector) selector.value = activeClassifier;

    try {
      const healthRes = await fetch(`${API_BASE}/api/health`);
      apiAvailable = healthRes.ok;
    } catch {
      apiAvailable = false;
    }

    if (apiAvailable) {
      await loadStatsFromApi();
      await fetchExplorerPassengers();
      await loadPredictionHistory();
    } else {
      const sampleResponse = await fetch('passengers_sample.json');
      if (!sampleResponse.ok) throw new Error("Failed to load passenger sample");
      passengerSample = await sampleResponse.json();
      filteredPassengers = [...passengerSample];
      updateKpis(null);
    }

    const indicator = document.getElementById('modelStatusIndicator');
    const statusText = document.getElementById('modelStatusText');
    indicator.classList.add('ready');
    statusText.innerText = apiAvailable
      ? "Model Ready · MongoDB Connected"
      : "Model Ready (RF, LR, DT, SVM)";

    renderPreprocessingPanel();
    renderSystemModules();
    renderModelComparisonTable();
    updateBestModelKpi();

    renderDashboardCharts();
    computePrediction();
    console.log("App initialized.", apiAvailable ? "Backend + MongoDB active." : "Offline JSON mode.");
  } catch (err) {
    console.error("Initialization error:", err);
    document.getElementById('modelStatusText').innerText = "Load failed: JSON files missing";
  }
}

async function loadStatsFromApi() {
  try {
    const res = await fetch(`${API_BASE}/api/passengers/stats/extended`);
    if (!res.ok) return;
    const stats = await res.json();
    if (!stats.empty) {
      mergeExtendedChartData(stats);
    }
    updateKpis(stats);
  } catch (err) {
    console.warn("Could not load stats from API:", err);
    updateKpis(null);
  }
}

function mergeExtendedChartData(stats) {
  if (!modelAssets || !stats) return;
  modelAssets.chart_data = {
    ...modelAssets.chart_data,
    class_sex: stats.class_sex || modelAssets.chart_data.class_sex,
    age_dist: stats.age_dist || modelAssets.chart_data.age_dist,
    ports: stats.ports || modelAssets.chart_data.ports,
    family: stats.family || modelAssets.chart_data.family,
    pclass_dist: stats.pclass_dist || modelAssets.chart_data.pclass_dist,
    fares: stats.fares || modelAssets.chart_data.fares,
    gender_survival: stats.gender_survival,
    age_group_rates: stats.age_group_rates,
  };
  window._extendedStats = stats;
}

function updateKpis(extendedStats) {
  const total = extendedStats?.total ?? (passengerSample ? passengerSample.length : 891);
  const survivalRate = extendedStats?.survivalRate ?? 38.4;
  const femaleRate = extendedStats?.femaleSurvivalRate ?? 74.2;
  const maleRate = extendedStats?.maleSurvivalRate ?? 18.9;

  document.getElementById('kpiTotal').innerText = String(total);
  document.getElementById('kpiSurvivalRate').innerHTML = `${Number(survivalRate).toFixed(1)}<span>%</span>`;
  document.getElementById('kpiFemaleSurvival').innerHTML = `${Number(femaleRate).toFixed(1)}<span>%</span>`;
  document.getElementById('kpiMaleSurvival').innerHTML = `${Number(maleRate).toFixed(1)}<span>%</span>`;
  updateBestModelKpi();
}

function updateBestModelKpi() {
  const el = document.getElementById('kpiBestModel');
  const badge = document.getElementById('bestModelBadge');
  if (!modelAssets || !el) return;
  const best = modelAssets.best_model || 'rf';
  const labels = { lr: 'Logistic Regression', dt: 'Decision Tree', rf: 'Random Forest', svm: 'SVM', ensemble: 'Ensemble' };
  const auc = modelAssets.metrics[best]?.auc;
  const label = labels[best] || best.toUpperCase();
  el.innerText = auc != null ? `${label} (${(auc * 100).toFixed(1)}%)` : label;
  if (badge) badge.innerText = `Best: ${label}`;
}

async function fetchExplorerPassengers() {
  if (!apiAvailable) {
    renderExplorerTable();
    return;
  }

  const search = document.getElementById('explorerSearch')?.value || '';
  const pclass = document.getElementById('filterClass')?.value || 'all';
  const sex = document.getElementById('filterSex')?.value || 'all';
  const survived = document.getElementById('filterSurvived')?.value || 'all';

  const params = new URLSearchParams({
    page: currentPage,
    limit: rowsPerPage,
    search,
    pclass,
    sex,
    survived,
  });

  try {
    const res = await fetch(`${API_BASE}/api/passengers?${params}`);
    if (!res.ok) throw new Error('Failed to fetch passengers');
    const data = await res.json();
    filteredPassengers = data.passengers;
    explorerPagination = data.pagination;
    renderExplorerTable();
  } catch (err) {
    console.error('Explorer fetch error:', err);
  }
}

async function saveCurrentPrediction() {
  if (!apiAvailable || !lastPredictionRawX) {
    showToast('Backend not connected — start the server with MongoDB.', 'warning');
    return;
  }

  const [
    pclass, sex, age, sibsp, parch, fare, embarked,
    family_size, is_alone, title, has_cabin, deck,
    fare_per_person, age_group, ticket_group_size, family_type
  ] = lastPredictionRawX;

  const nameInput = document.getElementById('input_PassengerName').value.trim();
  const ticketInput = document.getElementById('input_Ticket').value.trim();
  const cabinInput = document.getElementById('input_Cabin').value.trim();

  try {
    const res = await fetch(`${API_BASE}/api/predictions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        passengerName: nameInput || 'Unnamed Predictor Passenger',
        pclass,
        sex,
        age,
        sibsp,
        parch,
        ticket: ticketInput,
        fare,
        cabin: cabinInput,
        embarked,
        classifier: activeClassifier,
        survivalProbability: lastPredictionProb,
        predictedSurvived: lastPredictionProb >= 0.5,
      }),
    });
    if (!res.ok) throw new Error('Save failed');
    showToast('Prediction saved to MongoDB!', 'success');
    await loadPredictionHistory();
  } catch (err) {
    console.error(err);
    showToast('Could not save prediction.', 'danger');
  }
}

async function loadPredictionHistory() {
  const list = document.getElementById('predictionHistoryList');
  if (!list || !apiAvailable) return;

  try {
    const res = await fetch(`${API_BASE}/api/predictions?limit=8`);
    if (!res.ok) return;
    const { predictions } = await res.json();
    list.innerHTML = '';

    if (!predictions.length) {
      list.innerHTML = '<li class="history-empty">No saved predictions yet.</li>';
      return;
    }

    predictions.forEach((p) => {
      const li = document.createElement('li');
      const sexLabel = p.sex === 1 ? 'Male' : 'Female';
      const pct = (p.survivalProbability * 100).toFixed(1);
      const date = new Date(p.createdAt).toLocaleString();
      const modelLabel = p.classifier ? p.classifier.toUpperCase() : 'RF';
      li.className = 'history-item';
      li.innerHTML = `
        <div>
          <span style="font-weight:600; color: var(--text-main);">${p.passengerName || 'Unnamed'}</span><br>
          <span style="font-size:0.8rem; color:var(--text-muted);">${sexLabel}, age ${Math.round(p.age)}, class ${p.pclass} · [${modelLabel}]</span>
        </div>
        <div style="text-align: right;">
          <span class="history-prob ${p.predictedSurvived ? 'plus' : ''}">${pct}%</span><br>
          <span class="history-date">${date}</span>
        </div>
      `;
      list.appendChild(li);
    });
  } catch (err) {
    console.warn('History load failed:', err);
  }
}

async function clearPredictionHistory() {
  if (!apiAvailable) {
    showToast('Offline Mode - History is already clear.', 'warning');
    return;
  }
  if (!confirm('Are you sure you want to delete all saved predictions?')) return;
  
  try {
    const res = await fetch(`${API_BASE}/api/predictions`, { method: 'DELETE' });
    if (res.ok) {
      showToast('Saved predictions cleared.', 'success');
      await loadPredictionHistory();
    }
  } catch (err) {
    showToast('Clear history failed.', 'danger');
  }
}

function showToast(message, type = 'success') {
  let toast = document.getElementById('appToast');
  if (!toast) {
    toast = document.createElement('div');
    toast.id = 'appToast';
    toast.className = 'app-toast';
    document.body.appendChild(toast);
  }
  toast.className = `app-toast toast-${type} show`;
  toast.textContent = message;
  clearTimeout(toast._hideTimer);
  toast._hideTimer = setTimeout(() => toast.classList.remove('show'), 3200);
}

// ── 3. MACHINE LEARNING LOGIC ──────────────────────────────────────────────

// Recursive evaluation of a Decision Tree Node
function evaluateTreeNode(node, scaledX) {
  if (node.leaf) {
    return node.prob;
  }
  const val = scaledX[node.feature_idx];
  if (val <= node.threshold) {
    return evaluateTreeNode(node.left, scaledX);
  } else {
    return evaluateTreeNode(node.right, scaledX);
  }
}

// Predict Decision Tree
function predictDecisionTree(scaledX) {
  const tree = modelAssets.models.dt;
  return evaluateTreeNode(tree, scaledX);
}

// Predict Random Forest
function predictRandomForest(scaledX) {
  const forest = modelAssets.models.rf;
  let sum = 0;
  for (let i = 0; i < forest.length; i++) {
    sum += evaluateTreeNode(forest[i], scaledX);
  }
  return sum / forest.length;
}

// Predict Logistic Regression
function predictLogisticRegression(scaledX) {
  const lr = modelAssets.models.lr;
  let z = lr.intercept;
  for (let i = 0; i < scaledX.length; i++) {
    z += lr.coef[i] * scaledX[i];
  }
  return 1 / (1 + Math.exp(-z));
}

// Predict Support Vector Machine (RBF kernel + Platt scaling)
function predictSVM(scaledX) {
  const svm = modelAssets.models.svm;
  const svs = svm.support_vectors;
  const coefs = svm.dual_coef;
  const intercept = svm.intercept;
  const gamma = svm.gamma;
  
  let sum = intercept;
  for (let i = 0; i < svs.length; i++) {
    let distSq = 0;
    for (let j = 0; j < scaledX.length; j++) {
      const diff = scaledX[j] - svs[i][j];
      distSq += diff * diff;
    }
    const kernelVal = Math.exp(-gamma * distSq);
    sum += coefs[i] * kernelVal;
  }
  
  // Platt scaling: P(y=1|x) = 1 / (1 + exp(probA * decision_value + probB))
  return 1 / (1 + Math.exp(svm.probA * sum + svm.probB));
}

// Predict Ensemble (average probability of all 4 models)
function predictEnsemble(scaledX) {
  const lr = predictLogisticRegression(scaledX);
  const dt = predictDecisionTree(scaledX);
  const rf = predictRandomForest(scaledX);
  const svm = predictSVM(scaledX);
  return (lr + dt + rf + svm) / 4;
}

// Get scaled feature vector
function getScaledFeatures(rawX) {
  const mean = modelAssets.scaler.mean;
  const scale = modelAssets.scaler.scale;
  return rawX.map((val, idx) => (val - mean[idx]) / scale[idx]);
}

// Master prediction function
function predictSurvival(rawX) {
  if (!modelAssets) return 0.0;
  const scaledX = getScaledFeatures(rawX);
  return predictSurvivalScaled(scaledX);
}

// Helper predicting from pre-scaled inputs directly
function predictSurvivalScaled(scaledX) {
  if (activeClassifier === 'rf') return predictRandomForest(scaledX);
  if (activeClassifier === 'lr') return predictLogisticRegression(scaledX);
  if (activeClassifier === 'dt') return predictDecisionTree(scaledX);
  if (activeClassifier === 'svm') return predictSVM(scaledX);
  if (activeClassifier === 'ensemble') return predictEnsemble(scaledX);
  return 0.0;
}

// Change classifier
function setClassifier(modelType) {
  activeClassifier = modelType;
  
  const selector = document.getElementById('classifierSelect');
  if (selector) selector.value = modelType;
  
  // Update model formulas and metrics
  updateModelMetricsDisplay();

  // Recompute charts/predictions
  if (activeTab === 'dashboard') {
    renderDashboardCharts();
  } else if (activeTab === 'predictor') {
    computePrediction();
  } else if (activeTab === 'modellab') {
    renderModelComparisonTable();
    renderClassificationReport();
    renderModelLabImportanceChart();
  }
}

function updateModelMetricsDisplay() {
  if (!modelAssets) return;
  const metrics = modelAssets.metrics[activeClassifier];
  
  document.getElementById('metricCV').innerText = (metrics.cv_mean * 100).toFixed(1) + "%";
  document.getElementById('metricTest').innerText = (metrics.test_acc * 100).toFixed(1) + "%";
  document.getElementById('metricAUC').innerText = (metrics.auc * 100).toFixed(1) + "%";
  const precEl = document.getElementById('metricPrecision');
  const recEl = document.getElementById('metricRecall');
  const f1El = document.getElementById('metricF1');
  if (precEl) precEl.innerText = ((metrics.precision ?? 0) * 100).toFixed(1) + "%";
  if (recEl) recEl.innerText = ((metrics.recall ?? 0) * 100).toFixed(1) + "%";
  if (f1El) f1El.innerText = ((metrics.f1 ?? 0) * 100).toFixed(1) + "%";
  
  const formulaBox = document.getElementById('modelFormulaBox');
  const typeText = document.getElementById('metricType');
  
  if (activeClassifier === 'rf') {
    typeText.innerText = "Random Forest Ensemble";
    formulaBox.innerText = "P(Survived) = 1/T * Σ_t(Tree_t(x)) \n[T = 30 estimators, Max Depth = 6]";
  } else if (activeClassifier === 'lr') {
    typeText.innerText = "Regularized Logistic Regression";
    formulaBox.innerText = "z = w0 + w1*Pclass + w2*Sex + w3*Age + w4*SibSp + w5*Parch + w6*Fare + ...\nP(Survived) = 1 / (1 + e^-z)";
  } else if (activeClassifier === 'dt') {
    typeText.innerText = "Decision Tree Classifier";
    formulaBox.innerText = "P(Survived) = Leaf_Probability(x) \n[Single tree traversal, Max Depth = 6]";
  } else if (activeClassifier === 'svm') {
    typeText.innerText = "Support Vector Classifier";
    formulaBox.innerText = "f(x) = Σ_i(α_i * y_i * K(x_i, x)) + b  [RBF Kernel]\nP(Survived) = 1 / (1 + e^(A*f(x) + B))  [Platt Calibrated]";
  } else if (activeClassifier === 'ensemble') {
    typeText.innerText = "Voting Ensemble (Averaged)";
    formulaBox.innerText = "P(Survived) = 1/4 * [P_RF(x) + P_LR(x) + P_DT(x) + P_SVM(x)]";
  }
}

// ── 4. PREDICTOR PAGE INTERFACES ───────────────────────────────────────────

function updateSliderLabel(fieldName, val) {
  const label = document.getElementById(`label_${fieldName}`);
  if (fieldName === 'Fare') {
    label.innerText = parseFloat(val).toFixed(2);
  } else {
    label.innerText = Math.round(val);
  }
}

function setSegment(fieldName, val) {
  const buttons = document.querySelectorAll(`.segment-btn[data-field="${fieldName}"]`);
  buttons.forEach(btn => {
    btn.classList.toggle('active', btn.getAttribute('data-val') == val);
  });
  document.getElementById(`input_${fieldName}`).value = val;
  computePrediction();
}

function adjustCounter(fieldName, delta) {
  const hiddenInput = document.getElementById(`input_${fieldName}`);
  const counterVal = document.getElementById(`counter_${fieldName}`);
  let current = parseInt(hiddenInput.value);
  let newVal = Math.max(0, Math.min(8, current + delta));
  
  hiddenInput.value = newVal;
  counterVal.innerText = newVal;
  computePrediction();
}

// Title extraction helper
function extractTitle(name) {
  if (!name) return 'Mr';
  const parts = name.split(',');
  if (parts.length < 2) return 'Mr';
  const salutation = parts[1].split('.')[0].trim();
  if (salutation === 'Mlle' || salutation === 'Ms') return 'Miss';
  if (salutation === 'Mme') return 'Mrs';
  if (['Lady', 'the Countess', 'Countess', 'Dona'].includes(salutation)) return 'Mrs';
  if (['Sir', 'Don', 'Jonkheer', 'Major', 'Col', 'Capt', 'Rev', 'Dr', 'Master'].includes(salutation)) {
    if (salutation === 'Master') return 'Master';
    if (['Dr', 'Rev', 'Col', 'Major', 'Capt'].includes(salutation)) return 'Special';
    return 'Mr';
  }
  return 'Mr';
}

// Javascript Automated Feature Engineering and Preprocessing
function engineerFeatures(pclass, sex, age, sibsp, parch, ticket, fare, cabin, embarked, name) {
  // Title
  const titleStr = extractTitle(name);
  
  // Imputation (if needed)
  let finalAge = parseFloat(age);
  if (isNaN(finalAge) || finalAge <= 0) {
    finalAge = modelAssets.impute_values.age_by_title[titleStr] || modelAssets.impute_values.global_median_age || 28.0;
  }
  
  let finalFare = parseFloat(fare);
  if (isNaN(finalFare) || finalFare < 0) {
    finalFare = modelAssets.impute_values.fare_by_class[String(pclass)] || modelAssets.impute_values.global_median_fare || 14.45;
  }
  
  // Family Size
  const family_size = sibsp + parch + 1;
  const is_alone = family_size === 1 ? 1 : 0;
  
  // Cabin & Deck
  const has_cabin = cabin && cabin.trim().toLowerCase() !== 'unknown' && cabin.trim() !== '' ? 1 : 0;
  const deckStr = has_cabin ? cabin.trim().toUpperCase().charAt(0) : 'U';
  const deckVal = modelAssets.encoders.deck[deckStr] !== undefined ? modelAssets.encoders.deck[deckStr] : 0;
  
  // Fare per person
  const fare_per_person = finalFare / family_size;
  
  // Age Group: Child=0 (age < 12), Teen=1 (< 18), Adult=2 (< 60), Senior=3
  let ageGroupVal = 2; // Adult
  if (finalAge < 12) ageGroupVal = 0;
  else if (finalAge < 18) ageGroupVal = 1;
  else if (finalAge >= 60) ageGroupVal = 3;
  
  // Ticket group size
  let ticketGroupSize = 1;
  if (ticket && ticket.trim() !== '') {
    // Count ticket matches in sample list
    const sample = passengerSample || filteredPassengers || [];
    const count = sample.filter(p => p.ticket === ticket).length;
    ticketGroupSize = Math.max(1, count);
  }
  
  // Family type
  const familyTypeStr = family_size === 1 ? 'Alone' : family_size <= 4 ? 'Small' : 'Large';
  const familyTypeVal = modelAssets.encoders.family_type[familyTypeStr] !== undefined ? modelAssets.encoders.family_type[familyTypeStr] : 0;
  
  // Encoded values
  const sexVal = sex; // female=0, male=1
  const embarkedVal = embarked; // C=0, Q=1, S=2
  const titleVal = modelAssets.encoders.title[titleStr] !== undefined ? modelAssets.encoders.title[titleStr] : 0;
  
  return [
    pclass, sexVal, finalAge, sibsp, parch, finalFare, embarkedVal,
    family_size, is_alone, titleVal, has_cabin, deckVal,
    fare_per_person, ageGroupVal, ticketGroupSize, familyTypeVal
  ];
}

// Compute the prediction based on Form Inputs
function computePrediction() {
  if (!modelAssets) return;
  
  // Extract values
  const name = document.getElementById('input_PassengerName').value;
  const pclass = parseFloat(document.getElementById('input_Pclass').value);
  const sex = parseFloat(document.getElementById('input_Sex').value);
  const age = parseFloat(document.getElementById('input_Age').value);
  const sibsp = parseFloat(document.getElementById('input_SibSp').value);
  const parch = parseFloat(document.getElementById('input_Parch').value);
  const fare = parseFloat(document.getElementById('input_Fare').value);
  const embarked = parseFloat(document.getElementById('input_Embarked').value);
  const ticket = document.getElementById('input_Ticket').value;
  const cabin = document.getElementById('input_Cabin').value;
  
  // Run JS Automated Feature Engineering
  const rawX = engineerFeatures(pclass, sex, age, sibsp, parch, ticket, fare, cabin, embarked, name);
  const prob = predictSurvival(rawX);
  
  lastPredictionRawX = rawX;
  lastPredictionProb = prob;

  updatePredictionUI(prob, rawX);
}

// Update the Predictor UI with probability, explanation, and what-ifs
function updatePredictionUI(prob, rawX) {
  // Update Percentage Gauge
  const percentText = document.getElementById('probPercent');
  percentText.innerText = (prob * 100).toFixed(1) + "%";
  
  // SVG Stroke offset animation
  const fillCircle = document.getElementById('gaugeFill');
  const circumference = 439.6; // 2 * pi * 70
  const offset = circumference - (prob * circumference);
  fillCircle.style.strokeDashoffset = offset;
  
  // Set Color based on probability
  let color = 'var(--danger)';
  let riskLabel = 'High Risk';
  let riskClass = 'danger';
  if (prob >= 0.6) {
    color = 'var(--success)';
    riskLabel = 'Low Risk';
    riskClass = 'success';
  } else if (prob >= 0.35) {
    color = 'var(--warning)';
    riskLabel = 'Medium Risk';
    riskClass = 'warning';
  }
  fillCircle.style.stroke = color;
  percentText.style.color = color;
  
  // Badge and result cards
  const resultBadge = document.getElementById('resultBadge');
  if (prob >= 0.50) {
    resultBadge.innerText = "Predicted to Survive";
    resultBadge.className = "result-badge badge-survived";
  } else {
    resultBadge.innerText = "Predicted to Perish";
    resultBadge.className = "result-badge badge-died";
  }

  // Update confidence level & risk assessment
  const confidencePill = document.getElementById('confidencePill');
  const riskPill = document.getElementById('riskPill');
  
  // Confidence score: high if prediction is far from decision boundary (0.5), low if close
  const confidenceDiff = Math.abs(prob - 0.5);
  let confidenceLabel = 'Confidence: Medium';
  let confClass = 'warning';
  if (confidenceDiff > 0.25) {
    confidenceLabel = 'Confidence: High';
    confClass = 'success';
  } else if (confidenceDiff < 0.1) {
    confidenceLabel = 'Confidence: Low';
    confClass = 'danger';
  }
  
  confidencePill.innerText = confidenceLabel;
  confidencePill.className = `assessment-pill ${confClass}`;
  riskPill.innerText = riskLabel;
  riskPill.className = `assessment-pill ${riskClass}`;
  
  // Summary explanation paragraph
  const pclassStr = rawX[0] === 1 ? '1st Class (Upper)' : rawX[0] === 2 ? '2nd Class (Middle)' : '3rd Class (Lower)';
  const sexStr = rawX[1] === 1 ? 'male' : 'female';
  const ageVal = Math.round(rawX[2]);
  const familyCount = rawX[7] - 1;
  const embarkedStr = rawX[6] === 0 ? 'Cherbourg' : rawX[6] === 1 ? 'Queenstown' : 'Southampton';
  
  let desc = `A ${ageVal}-year-old ${sexStr} passenger traveling in ${pclassStr} class, `;
  desc += `embarking from ${embarkedStr}. `;
  if (familyCount === 0) {
    desc += "Traveling alone, ";
  } else {
    desc += `traveling with ${familyCount} family member(s), `;
  }
  desc += `with a ticket fare of £${rawX[5].toFixed(2)}. `;
  
  let outcomeText = "";
  if (prob >= 0.7) {
    outcomeText = `<strong style="color: var(--success)">highly likely to survive</strong> the disaster.`;
  } else if (prob >= 0.5) {
    outcomeText = `<span style="color: var(--success)">likely to survive</span>, though survival is not guaranteed.`;
  } else if (prob >= 0.3) {
    outcomeText = `<span style="color: var(--warning)">unlikely to survive</span>, facing significant risk.`;
  } else {
    outcomeText = `<strong style="color: var(--danger)">highly unlikely to survive</strong>, with minimal chance of rescue.`;
  }
  
  document.getElementById('resultText').innerHTML = desc + `The model predicts this passenger is ${outcomeText}`;

  // ── WHAT-IF ANALYSES & SHAP EXPLANATION ─────────────────────────────────
  const scaledX = getScaledFeatures(rawX);
  const explanations = explainPrediction(scaledX, prob);
  renderExplainabilityChart(explanations);
  renderEngineeredFeaturesTable(rawX);
  generateWhatIfScenarios(rawX, prob);
}

function renderEngineeredFeaturesTable(rawX) {
  const container = document.getElementById('engineeredFeaturesTable');
  if (!container) return;
  const titleNames = ['Mr', 'Miss', 'Mrs', 'Master', 'Special'];
  const deckNames = ['Unknown', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'T'];
  const ageGroups = ['Child', 'Teen', 'Adult', 'Senior'];
  const familyTypes = ['Alone', 'Small', 'Large'];
  const items = [
    ['Family Size', rawX[7]],
    ['Is Alone', rawX[8] ? 'Yes' : 'No'],
    ['Title', titleNames[rawX[9]] || 'Mr'],
    ['Has Cabin', rawX[10] ? 'Yes' : 'No'],
    ['Deck', deckNames[rawX[11]] || 'U'],
    ['Fare / Person', `£${rawX[12].toFixed(2)}`],
    ['Age Group', ageGroups[rawX[13]] || 'Adult'],
    ['Ticket Group Size', rawX[14]],
    ['Family Type', familyTypes[rawX[15]] || 'Alone'],
  ];
  container.innerHTML = items.map(([k, v]) =>
    `<div class="engineered-feature-item"><span class="ef-label">${k}</span><span class="ef-value">${v}</span></div>`
  ).join('');
}

function renderPreprocessingPanel() {
  const grid = document.getElementById('preprocessingGrid');
  if (!grid || !modelAssets) return;
  const outliers = modelAssets.outliers || {};
  const dupCount = window._extendedStats?.duplicatesCount ?? 0;
  const steps = [
    { name: 'Missing Value Handling', status: 'Active', detail: 'Age by title, fare by class, embarked mode' },
    { name: 'Data Cleaning', status: 'Active', detail: 'Name/ticket/cabin normalization' },
    { name: 'Categorical Encoding', status: 'Active', detail: 'Sex, embarked, title, deck, family type' },
    { name: 'Feature Scaling', status: 'Active', detail: 'StandardScaler (16 features)' },
    { name: 'Outlier Detection', status: 'IQR Method', detail: `Age: ${outliers.age?.outlier_count ?? 0}, Fare: ${outliers.fare?.outlier_count ?? 0}` },
    { name: 'Data Validation', status: 'Active', detail: 'Required fields enforced on upload' },
    { name: 'Duplicate Removal', status: dupCount ? 'Found' : 'Clean', detail: `${dupCount} duplicate groups in DB` },
  ];
  grid.innerHTML = steps.map((s) => `
    <div class="preprocess-step">
      <div class="preprocess-step-header">
        <span class="preprocess-name">${s.name}</span>
        <span class="preprocess-status">${s.status}</span>
      </div>
      <p class="preprocess-detail">${s.detail}</p>
    </div>
  `).join('');
}

// ── 5. EXPLAINABLE AI (SHAP-like drop-one-out feature contribution) ───────
function explainPrediction(scaledX, currentProb) {
  const featureNamesReadable = [
    'Class (Pclass)', 'Gender (Sex)', 'Age', 'Siblings (SibSp)', 'Parents (Parch)', 'Ticket Fare', 'Embarkation Port',
    'Family Size', 'Alone Status', 'Social Title', 'Has Cabin', 'Cabin Deck',
    'Fare Per Person', 'Age Category', 'Ticket Group Size', 'Family Type'
  ];
  
  const explanations = [];
  for (let i = 0; i < scaledX.length; i++) {
    const modifiedX = [...scaledX];
    modifiedX[i] = 0; // Replace with feature mean (which is 0 after Standard Scaling)
    const probWithout = predictSurvivalScaled(modifiedX);
    const diff = currentProb - probWithout;
    explanations.push({
      name: featureNamesReadable[i],
      weight: diff
    });
  }
  
  // Sort by absolute influence descending and return top 6
  return explanations
    .sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight))
    .slice(0, 6);
}

function renderExplainabilityChart(explanations) {
  const ctx = document.getElementById('chartExplainability').getContext('2d');
  
  if (currentCharts.explainability) {
    currentCharts.explainability.destroy();
  }
  
  const labels = explanations.map(e => e.name);
  const weights = explanations.map(e => e.weight);
  const colors = weights.map(w => w >= 0 ? '#10b981' : '#f43f5e'); // Green for survival, Red for death
  
  currentCharts.explainability = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: labels,
      datasets: [{
        label: 'Contribution Weight',
        data: weights,
        backgroundColor: colors,
        borderRadius: 4
      }]
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: {
          ticks: { callback: (val) => (val * 100).toFixed(0) + '%' },
          grid: { color: 'rgba(255,255,255,0.05)' }
        },
        y: {
          grid: { display: false }
        }
      },
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: (item) => {
              const val = (item.raw * 100).toFixed(1);
              const sign = item.raw >= 0 ? '+' : '';
              return `${sign}${val}% impact on survival probability`;
            }
          }
        }
      }
    }
  });
}

function generateWhatIfScenarios(rawX, currentProb) {
  const container = document.getElementById('whatIfContainer');
  container.innerHTML = '';
  
  const scenarios = [];
  
  // What if Gender is swapped?
  const swapSexX = [...rawX];
  swapSexX[1] = rawX[1] === 1 ? 0 : 1;
  scenarios.push({
    label: rawX[1] === 1 ? "Change gender to Female" : "Change gender to Male",
    field: 'Sex',
    val: swapSexX[1],
    prob: predictSurvival(swapSexX)
  });
  
  // What if Class is upgraded/downgraded?
  if (rawX[0] > 1) {
    const upgradeX = [...rawX];
    upgradeX[0] = 1;
    upgradeX[5] = Math.max(upgradeX[5], 80.0); // Boost fare for 1st class
    scenarios.push({
      label: "Upgrade class to 1st Class",
      field: 'Pclass',
      val: 1,
      extra: () => {
        setSegment('Pclass', 1);
        document.getElementById('input_Fare').value = 80;
        updateSliderLabel('Fare', 80);
      },
      prob: predictSurvival(upgradeX)
    });
  } else {
    const downgradeX = [...rawX];
    downgradeX[0] = 3;
    downgradeX[5] = 8.05; // Drop fare for 3rd class
    scenarios.push({
      label: "Downgrade class to 3rd Class",
      field: 'Pclass',
      val: 3,
      extra: () => {
        setSegment('Pclass', 3);
        document.getElementById('input_Fare').value = 8.05;
        updateSliderLabel('Fare', 8.05);
      },
      prob: predictSurvival(downgradeX)
    });
  }
  
  // What if Embarkation is Cherbourg (usually higher survival)?
  if (rawX[6] !== 0) {
    const cherbourgX = [...rawX];
    cherbourgX[6] = 0;
    scenarios.push({
      label: "Change Embarked to Cherbourg",
      field: 'Embarked',
      val: 0,
      prob: predictSurvival(cherbourgX)
    });
  } else {
    const southamptonX = [...rawX];
    southamptonX[6] = 2;
    scenarios.push({
      label: "Change Embarked to Southampton",
      field: 'Embarked',
      val: 2,
      prob: predictSurvival(southamptonX)
    });
  }
  
  // What if the passenger was a young child?
  if (rawX[2] > 6) {
    const childX = [...rawX];
    childX[2] = 4;
    scenarios.push({
      label: "Reduce Age to 4 (Child)",
      field: 'Age',
      val: 4,
      prob: predictSurvival(childX)
    });
  }

  // Render scenarios
  scenarios.forEach(sc => {
    const diff = sc.prob - currentProb;
    if (Math.abs(diff) < 0.01) return; // Skip negligible changes
    
    const li = document.createElement('li');
    li.className = 'what-if-item';
    
    const isPlus = diff > 0;
    const diffStr = (diff * 100).toFixed(1) + "%";
    const diffClass = isPlus ? 'plus' : 'minus';
    const sign = isPlus ? '+' : '';
    
    li.innerHTML = `
      <span>${sc.label}</span>
      <span class="what-if-diff ${diffClass}">${sign}${diffStr}</span>
    `;
    
    li.onclick = () => {
      if (sc.extra) {
        sc.extra();
      } else {
        if (sc.field === 'Sex' || sc.field === 'Pclass') {
          setSegment(sc.field, sc.val);
        } else if (sc.field === 'Age') {
          document.getElementById('input_Age').value = sc.val;
          updateSliderLabel('Age', sc.val);
        } else if (sc.field === 'Embarked') {
          document.getElementById('input_Embarked').value = sc.val;
        }
      }
      computePrediction();
    };
    
    container.appendChild(li);
  });
}

// ── 6. PASSENGER EXPLORER TABLE ────────────────────────────────────────────
function renderExplorerTable() {
  const tableBody = document.getElementById('explorerTableBody');
  if (!apiAvailable && !passengerSample) return;
  
  tableBody.innerHTML = '';
  
  const startIndex = (currentPage - 1) * rowsPerPage;
  const total = apiAvailable ? explorerPagination.total : filteredPassengers.length;
  const endIndex = apiAvailable
    ? Math.min(startIndex + filteredPassengers.length, total)
    : Math.min(startIndex + rowsPerPage, filteredPassengers.length);
  const paginatedList = apiAvailable
    ? filteredPassengers
    : filteredPassengers.slice(startIndex, endIndex);
  
  if (paginatedList.length === 0) {
    tableBody.innerHTML = `
      <tr>
        <td colspan="11" style="text-align: center; color: var(--text-muted); padding: 3rem;">
          No matching passengers found. Try adjusting your filters.
        </td>
      </tr>
    `;
    document.getElementById('paginationSummary').innerText = "0 passengers found";
    document.getElementById('btnPrevPage').disabled = true;
    document.getElementById('btnNextPage').disabled = true;
    return;
  }
  
  paginatedList.forEach((p, idx) => {
    const tr = document.createElement('tr');
    
    const survivedBadge = p.survived === 1 
      ? `<span class="row-badge survived">Survived</span>` 
      : `<span class="row-badge died">Perished</span>`;
      
    // Admin Edit/Delete icons
    const actions = `
      <div style="display: flex; gap: 0.5rem; justify-content: center;" onclick="event.stopPropagation()">
        <button class="btn-secondary" onclick="openEditPassengerModal('${p._id || idx}')" style="padding: 0.25rem 0.5rem; font-size: 0.75rem;">Edit</button>
        <button class="btn-secondary" onclick="deletePassenger('${p._id || idx}')" style="padding: 0.25rem 0.5rem; font-size: 0.75rem; border-color: var(--danger); color: var(--danger);">Delete</button>
      </div>
    `;

    tr.innerHTML = `
      <td>${p.passengerId || (startIndex + idx + 1)}</td>
      <td style="font-weight: 500; text-align: left;">${p.name}</td>
      <td style="text-transform: capitalize;">${p.sex}</td>
      <td>${p.age ? Math.round(p.age) : 'Unknown'}</td>
      <td>${p.pclass === 1 ? '1st' : p.pclass === 2 ? '2nd' : '3rd'} Class</td>
      <td style="font-family: 'JetBrains Mono', monospace; font-size: 0.8rem;">${p.ticket || '--'}</td>
      <td style="font-family: 'JetBrains Mono', monospace;">£${p.fare.toFixed(2)}</td>
      <td>${p.cabin || 'Unknown'}</td>
      <td>${p.sibsp + p.parch}</td>
      <td>${survivedBadge}</td>
      <td>${actions}</td>
    `;
    
    // Clicking table row pre-fills the predictor
    tr.style.cursor = 'pointer';
    tr.onclick = () => {
      prefillPredictorFromPassenger(p);
    };
    
    tableBody.appendChild(tr);
  });
  
  const displayEnd = paginatedList.length ? startIndex + paginatedList.length : 0;
  document.getElementById('paginationSummary').innerText =
    total === 0
      ? '0 passengers found'
      : `Showing ${startIndex + 1}-${displayEnd} of ${total} passengers`;
  document.getElementById('btnPrevPage').disabled = currentPage === 1;
  document.getElementById('btnNextPage').disabled =
    apiAvailable ? currentPage >= explorerPagination.totalPages : endIndex >= filteredPassengers.length;
}

function prefillPredictorFromPassenger(p) {
  document.getElementById('input_PassengerName').value = p.name;
  setSegment('Pclass', p.pclass);
  setSegment('Sex', p.sex === 'male' ? 1 : 0);
  
  document.getElementById('input_Age').value = p.age || 28;
  updateSliderLabel('Age', p.age || 28);
  
  document.getElementById('input_Fare').value = Math.min(500, p.fare);
  updateSliderLabel('Fare', p.fare);
  
  document.getElementById('input_Ticket').value = p.ticket || '';
  document.getElementById('input_Cabin').value = p.cabin || 'Unknown';
  
  document.getElementById('input_SibSp').value = p.sibsp;
  document.getElementById('counter_SibSp').innerText = p.sibsp;
  
  document.getElementById('input_Parch').value = p.parch;
  document.getElementById('counter_Parch').innerText = p.parch;
  
  const embarkedMap = { 'C': 0, 'Q': 1, 'S': 2 };
  const embarkedVal = embarkedMap[p.embarked] !== undefined ? embarkedMap[p.embarked] : 2;
  document.getElementById('input_Embarked').value = embarkedVal;
  
  computePrediction();
  
  // Switch to Predictor
  document.querySelector('.nav-item[data-tab="predictor"]').click();
  showToast(`Pre-filled attributes for ${p.name.split(',')[0]}!`, 'success');
}

function filterExplorerTable() {
  currentPage = 1;
  if (apiAvailable) {
    fetchExplorerPassengers();
    return;
  }

  const query = document.getElementById('explorerSearch').value.toLowerCase();
  const filterClass = document.getElementById('filterClass').value;
  const filterSex = document.getElementById('filterSex').value;
  const filterSurvived = document.getElementById('filterSurvived').value;

  filteredPassengers = passengerSample.filter((p) => {
    const matchQuery = p.name.toLowerCase().includes(query) || (p.ticket && p.ticket.toLowerCase().includes(query)) || (p.cabin && p.cabin.toLowerCase().includes(query));
    const matchClass = filterClass === 'all' || p.pclass == parseInt(filterClass);
    const matchSex = filterSex === 'all' || p.sex === filterSex;
    const matchSurvived = filterSurvived === 'all' || p.survived == parseInt(filterSurvived);
    return matchQuery && matchClass && matchSex && matchSurvived;
  });

  renderExplorerTable();
}

function changePage(direction) {
  currentPage += direction;
  if (apiAvailable) {
    fetchExplorerPassengers();
  } else {
    renderExplorerTable();
  }
}

// ── 7. BATCH CSV INFERENCE ─────────────────────────────────────────────────
let batchResults = null;

function setupDragAndDrop() {
  const dropZone = document.getElementById('dropZone');
  if (!dropZone) return;
  
  ['dragenter', 'dragover'].forEach(eventName => {
    dropZone.addEventListener(eventName, (e) => {
      e.preventDefault();
      dropZone.classList.add('dragover');
    }, false);
  });
  
  ['dragleave', 'drop'].forEach(eventName => {
    dropZone.addEventListener(eventName, (e) => {
      e.preventDefault();
      dropZone.classList.remove('dragover');
    }, false);
  });
  
  dropZone.addEventListener('drop', (e) => {
    const dt = e.dataTransfer;
    const files = dt.files;
    if (files.length > 0) {
      handleCsvFile(files[0]);
    }
  }, false);
}

function handleFileSelect(event) {
  const files = event.target.files;
  if (files.length > 0) {
    handleCsvFile(files[0]);
  }
}

function handleCsvFile(file) {
  if (file.type !== 'text/csv' && !file.name.endsWith('.csv')) {
    alert("Please upload a valid CSV file.");
    return;
  }
  
  const reader = new FileReader();
  reader.onload = (e) => {
    processCsvText(e.target.result);
  };
  reader.readAsText(file);
}

function processCsvText(csvText) {
  try {
    const lines = csvText.split(/\r?\n/);
    if (lines.length < 2) throw new Error("CSV has no data rows");
    
    const headers = parseCsvRow(lines[0]).map(h => h.trim().toLowerCase());
    
    // Find column indexes
    const idxName = headers.indexOf('name');
    const idxPclass = headers.indexOf('pclass');
    const idxSex = headers.indexOf('sex');
    const idxAge = headers.indexOf('age');
    const idxSibSp = headers.indexOf('sibsp');
    const idxParch = headers.indexOf('parch');
    const idxFare = headers.indexOf('fare');
    const idxEmbarked = headers.indexOf('embarked');
    const idxTicket = headers.indexOf('ticket');
    const idxCabin = headers.indexOf('cabin');
    
    if (idxPclass === -1 || idxSex === -1) {
      throw new Error("Missing required columns. CSV must contain at least 'Pclass' and 'Sex'.");
    }
    
    const outputRows = [];
    let survivorCount = 0;
    let diedCount = 0;
    
    // Imputers from model assets
    const ageMedian = modelAssets.impute_values.global_median_age || 28.0;
    const fareMedian = modelAssets.impute_values.global_median_fare || 14.45;
    const embarkedMode = modelAssets.impute_values.embarked_mode === 'C' ? 0 : modelAssets.impute_values.embarked_mode === 'Q' ? 1 : 2;
    
    const classSurvivors = {1: 0, 2: 0, 3: 0};
    const classTotal = {1: 0, 2: 0, 3: 0};
    
    for (let i = 1; i < lines.length; i++) {
      if (lines[i].trim() === '') continue;
      const cells = parseCsvRow(lines[i]);
      if (cells.length < headers.length) continue;
      
      const rawPclass = parseInt(cells[idxPclass]);
      const rawSexStr = cells[idxSex].trim().toLowerCase();
      const rawSex = rawSexStr.startsWith('female') || rawSexStr === '0' ? 0 : 1;
      
      const rawAgeVal = idxAge !== -1 ? parseFloat(cells[idxAge]) : NaN;
      const rawAge = isNaN(rawAgeVal) ? ageMedian : rawAgeVal;
      
      const rawSibSpVal = idxSibSp !== -1 ? parseInt(cells[idxSibSp]) : NaN;
      const rawSibSp = isNaN(rawSibSpVal) ? 0 : rawSibSpVal;
      
      const rawParchVal = idxParch !== -1 ? parseInt(cells[idxParch]) : NaN;
      const rawParch = isNaN(rawParchVal) ? 0 : rawParchVal;
      
      const rawFareVal = idxFare !== -1 ? parseFloat(cells[idxFare]) : NaN;
      const rawFare = isNaN(rawFareVal) ? fareMedian : rawFareVal;
      
      let rawEmbarked = embarkedMode;
      if (idxEmbarked !== -1) {
        const embStr = cells[idxEmbarked].trim().toUpperCase();
        if (embStr.startsWith('C')) rawEmbarked = 0;
        else if (embStr.startsWith('Q')) rawEmbarked = 1;
        else if (embStr.startsWith('S')) rawEmbarked = 2;
      }

      const passengerName = idxName !== -1 ? cells[idxName] : 'Batch Passenger';
      const ticket = idxTicket !== -1 ? cells[idxTicket] : '';
      const cabin = idxCabin !== -1 ? cells[idxCabin] : 'Unknown';
      
      // Feature Engineering
      const rawX = engineerFeatures(rawPclass, rawSex, rawAge, rawSibSp, rawParch, ticket, rawFare, cabin, rawEmbarked, passengerName);
      const prob = predictSurvival(rawX);
      const predictedSurvived = prob >= 0.50 ? 1 : 0;
      
      if (predictedSurvived === 1) {
        survivorCount++;
        classSurvivors[rawPclass] = (classSurvivors[rawPclass] || 0) + 1;
      } else {
        diedCount++;
      }
      classTotal[rawPclass] = (classTotal[rawPclass] || 0) + 1;
      
      const updatedRow = [...cells];
      updatedRow.push(prob.toFixed(4));
      updatedRow.push(predictedSurvived === 1 ? "Survived" : "Perished");
      outputRows.push(updatedRow);
    }
    
    const originalHeaders = parseCsvRow(lines[0]);
    batchResults = {
      headers: [...originalHeaders, 'Survival_Probability', 'Predicted_Outcome'],
      rows: outputRows,
      stats: {
        total: survivorCount + diedCount,
        survivors: survivorCount,
        deaths: diedCount,
        survivalRate: ((survivorCount / (survivorCount + diedCount)) * 100)
      }
    };
    
    // Render Batch stats
    const total = survivorCount + diedCount;
    document.getElementById('batchTotalRows').innerText = total;
    document.getElementById('batchSurvivors').innerText = survivorCount;
    document.getElementById('batchDeaths').innerText = diedCount;
    document.getElementById('batchSurvivalRate').innerHTML = ((survivorCount / total) * 100).toFixed(1) + `<span>%</span>`;
    
    // Toggle views
    document.getElementById('dropZone').style.display = 'none';
    document.getElementById('uploadResultsPanel').classList.add('active');
    
    renderBatchCharts(survivorCount, diedCount, classSurvivors, classTotal);

    const fileInput = document.getElementById('csvFileInput');
    const fileName = fileInput?.files?.[0]?.name || 'upload.csv';
    saveBatchToApi(fileName, total, survivorCount, diedCount, classSurvivors, classTotal);

  } catch (err) {
    alert("Error parsing CSV: " + err.message);
  }
}

function parseCsvRow(text) {
  let p = '', r = [];
  let q = false;
  for (let i = 0; i < text.length; i++) {
    let c = text[i];
    if (c === '"') { q = !q; }
    else if (c === ',' && !q) { r.push(p); p = ''; }
    else { p += c; }
  }
  r.push(p);
  return r;
}

function downloadBatchResults() {
  if (!batchResults) return;
  
  let csvContent = "data:text/csv;charset=utf-8,";
  csvContent += batchResults.headers.join(",") + "\n";
  
  batchResults.rows.forEach(row => {
    const formattedRow = row.map(cell => {
      const clean = String(cell).replace(/"/g, '""');
      return clean.includes(',') ? `"${clean}"` : clean;
    });
    csvContent += formattedRow.join(",") + "\n";
  });
  
  const encodedUri = encodeURI(csvContent);
  const link = document.createElement("a");
  link.setAttribute("href", encodedUri);
  link.setAttribute("download", "titanic_predictions_batch_output.csv");
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  showToast('Downloaded CSV Predictions!', 'success');
}

// ── 8. PDF REPORT GENERATOR ───────────────────────────────────────────────
function generateBatchPDFReport() {
  if (!batchResults) return;

  const pdfContainer = document.createElement('div');
  pdfContainer.className = 'pdf-report-container';
  pdfContainer.innerHTML = `
    <div class="pdf-header">
      <h1 style="font-size: 2rem; color: #1e1b4b; margin: 0;">🚢 Titanic Survival Batch Prediction Report</h1>
      <p style="color: #6366f1; font-weight: 500; margin: 0.25rem 0 0;">Generated by Antigravity Survival Predictor Engine</p>
      <p style="font-size: 0.8rem; color: #64748b; margin-top: 0.5rem;">Date: ${new Date().toLocaleString()} · Classifier: ${activeClassifier.toUpperCase()}</p>
    </div>

    <div class="pdf-grid">
      <div class="pdf-card">
        <h2 class="pdf-title">Prediction Summary</h2>
        <table class="pdf-table">
          <tr><th>Total Processed</th><td><strong>${batchResults.stats.total}</strong></td></tr>
          <tr><th>Predicted Survivors</th><td style="color: #10b981; font-weight:700;">${batchResults.stats.survivors}</td></tr>
          <tr><th>Predicted Deaths</th><td style="color: #f43f5e; font-weight:700;">${batchResults.stats.deaths}</td></tr>
          <tr><th>Overall Survival Rate</th><td><strong>${batchResults.stats.survivalRate.toFixed(1)}%</strong></td></tr>
        </table>
      </div>
      <div class="pdf-card">
        <h2 class="pdf-title">Model Performance Context</h2>
        <table class="pdf-table">
          <tr><th>Model Class</th><td>${modelAssets.metrics[activeClassifier].cv_mean > 0.8 ? 'High Accuracy' : 'Balanced'}</td></tr>
          <tr><th>Test Split Accuracy</th><td>${(modelAssets.metrics[activeClassifier].test_acc * 100).toFixed(1)}%</td></tr>
          <tr><th>Validation Folds</th><td>${modelAssets.metrics[activeClassifier].cv_mean ? '5 Folds' : 'N/A'}</td></tr>
          <tr><th>AUC Benchmark</th><td>${(modelAssets.metrics[activeClassifier].auc * 100).toFixed(1)}%</td></tr>
        </table>
      </div>
    </div>

    <div class="pdf-card" style="margin-bottom: 2rem;">
      <h2 class="pdf-title">Sample Predictions Breakdown (First 15 Rows)</h2>
      <table class="pdf-table" style="font-size: 0.8rem;">
        <thead>
          <tr style="background-color: #f1f5f9;">
            <th>Name</th>
            <th>Pclass</th>
            <th>Sex</th>
            <th>Age</th>
            <th>Probability</th>
            <th>Predicted Outcome</th>
          </tr>
        </thead>
        <tbody>
          ${batchResults.rows.slice(0, 15).map(row => {
            // Try to find Name (idx 1 usually) or guess from cell size
            const name = row[0] || 'Unknown';
            const pclass = row[1] || '3';
            const sex = row[2] || 'male';
            const age = row[3] || '28';
            const prob = row[row.length - 2];
            const outcome = row[row.length - 1];
            const isSurvived = outcome.includes('Survive');
            
            return `
              <tr>
                <td>${name}</td>
                <td>${pclass}</td>
                <td style="text-transform: capitalize;">${sex}</td>
                <td>${age}</td>
                <td style="font-family: monospace;">${(parseFloat(prob)*100).toFixed(1)}%</td>
                <td style="font-weight: 700; color: ${isSurvived ? '#10b981' : '#f43f5e'};">${outcome}</td>
              </tr>
            `;
          }).join('')}
        </tbody>
      </table>
      ${batchResults.rows.length > 15 ? `<p style="font-size: 0.8rem; color: #64748b; margin-top: 0.5rem; text-align: center;">... showing 15 of ${batchResults.rows.length} total rows ...</p>` : ''}
    </div>
  `;

  document.body.appendChild(pdfContainer);
  
  const options = {
    margin: 0.5,
    filename: `titanic_batch_report_${activeClassifier}.pdf`,
    image: { type: 'jpeg', quality: 0.98 },
    html2canvas: { scale: 2 },
    jsPDF: { unit: 'in', format: 'letter', orientation: 'portrait' }
  };

  html2pdf().from(pdfContainer).set(options).save().then(() => {
    document.body.removeChild(pdfContainer);
    showToast('Batch PDF report generated!', 'success');
  });
}

async function saveBatchToApi(fileName, total, survivors, deaths, classSurvivors, classTotal) {
  if (!apiAvailable || total === 0) return;
  try {
    await fetch(`${API_BASE}/api/batch`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        fileName,
        classifier: activeClassifier,
        totalRows: total,
        survivors,
        deaths,
        survivalRate: (survivors / total) * 100,
        classBreakdown: { survivors: classSurvivors, totals: classTotal },
      }),
    });
    showToast('Batch run saved to MongoDB.', 'success');
  } catch (err) {
    console.warn('Batch save failed:', err);
  }
}

// ── 9. DATA VISUALIZATION (CHART.JS) ───────────────────────────────────────
function renderDashboardCharts() {
  if (!modelAssets) return;
  
  cleanupCharts();
  
  const ctxClassSex = document.getElementById('chartClassSex').getContext('2d');
  const ctxAgeSurvival = document.getElementById('chartAgeSurvival').getContext('2d');
  const ctxPclassDist = document.getElementById('chartPclassDist').getContext('2d');
  const ctxPorts = document.getElementById('chartPorts').getContext('2d');
  const ctxFamily = document.getElementById('chartFamily').getContext('2d');
  const ctxImportance = document.getElementById('chartImportance').getContext('2d');
  const ctxConfusion = document.getElementById('chartConfusion').getContext('2d');
  const ctxCurves = document.getElementById('chartComparisonCurves').getContext('2d');
  const ctxCorrelation = document.getElementById('chartCorrelation').getContext('2d');
  
  const chartData = modelAssets.chart_data;
  const metrics = modelAssets.metrics[activeClassifier];

  Chart.defaults.color = 'var(--text-muted)';
  Chart.defaults.borderColor = 'rgba(255,255,255,0.05)';
  
  // (a) Pclass & Sex Grouped bar chart
  currentCharts.classSex = new Chart(ctxClassSex, {
    type: 'bar',
    data: {
      labels: chartData.class_sex.categories,
      datasets: [
        {
          label: 'Females',
          data: chartData.class_sex.female,
          backgroundColor: '#e05c7a',
          borderRadius: 6
        },
        {
          label: 'Males',
          data: chartData.class_sex.male,
          backgroundColor: '#4a90d9',
          borderRadius: 6
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: {
          min: 0,
          max: 1.0,
          ticks: { callback: (val) => (val * 100) + '%' }
        }
      },
      plugins: {
        legend: { labels: { color: 'var(--text-main)' } }
      }
    }
  });
  
  // (b) Age Distribution stacked bar chart
  currentCharts.age = new Chart(ctxAgeSurvival, {
    type: 'bar',
    data: {
      labels: chartData.age_dist.bins || chartData.age_dist.categories,
      datasets: [
        {
          label: 'Survived',
          data: chartData.age_dist.survived,
          backgroundColor: 'rgba(16, 185, 129, 0.7)',
          borderRadius: 4
        },
        {
          label: 'Perished',
          data: chartData.age_dist.died,
          backgroundColor: 'rgba(244, 63, 94, 0.7)',
          borderRadius: 4
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { stacked: true },
        y: { stacked: true }
      },
      plugins: {
        legend: { labels: { color: 'var(--text-main)' } }
      }
    }
  });

  // (c) Pclass Doughnut Chart (Class Distribution)
  currentCharts.pclassDist = new Chart(ctxPclassDist, {
    type: 'doughnut',
    data: {
      labels: chartData.pclass_dist ? chartData.pclass_dist.labels : ['1st Class', '2nd Class', '3rd Class'],
      datasets: [{
        data: chartData.pclass_dist ? chartData.pclass_dist.counts : [216, 184, 491],
        backgroundColor: ['rgba(99, 102, 241, 0.75)', 'rgba(139, 92, 246, 0.75)', 'rgba(244, 63, 94, 0.75)'],
        borderWidth: 1,
        borderColor: 'var(--bg-secondary)'
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { position: 'right', labels: { boxWidth: 12, color: 'var(--text-muted)' } }
      }
    }
  });

  // (d) Embarkation Port Rates
  currentCharts.ports = new Chart(ctxPorts, {
    type: 'bar',
    data: {
      labels: chartData.ports ? chartData.ports.labels : ['Cherbourg', 'Queenstown', 'Southampton'],
      datasets: [{
        label: 'Survival Rate',
        data: chartData.ports ? chartData.ports.rates : [55.3, 38.9, 33.6],
        backgroundColor: 'rgba(16, 185, 129, 0.7)',
        borderRadius: 4
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { min: 0, max: 100, ticks: { callback: (val) => val + '%' } }
      },
      plugins: { legend: { display: false } }
    }
  });

  // (e) Family Size Rates
  currentCharts.family = new Chart(ctxFamily, {
    type: 'line',
    data: {
      labels: chartData.family ? chartData.family.sizes.map(s => `Size ${s}`) : ['Size 1', 'Size 2', 'Size 3', 'Size 4', 'Size 5+'],
      datasets: [{
        label: 'Survival Rate',
        data: chartData.family ? chartData.family.rates : [30, 55, 57, 72, 15],
        borderColor: 'var(--accent-indigo)',
        backgroundColor: 'rgba(99, 102, 241, 0.15)',
        tension: 0.35,
        fill: true
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { min: 0, max: 100, ticks: { callback: (val) => val + '%' } }
      },
      plugins: { legend: { display: false } }
    }
  });
  
  // (f) Feature Importances
  const importanceLabels = ['Class', 'Gender', 'Age', 'Siblings', 'Parents', 'Fare', 'Port', 'Fam Size', 'Is Alone', 'Title', 'Has Cabin', 'Cabin Deck', 'Fare/Person', 'Age Group', 'Tkt Group', 'Fam Type'];
  let impData = [...metrics.importances];
  
  if (activeClassifier === 'lr') {
    impData = impData.map(val => Math.abs(val));
    const sum = impData.reduce((a,b) => a+b, 0);
    impData = impData.map(val => sum > 0 ? (val / sum) : 0);
  }
  
  const sortedIndices = impData.map((val, idx) => idx).sort((a, b) => impData[a] - impData[b]);
  
  currentCharts.importance = new Chart(ctxImportance, {
    type: 'bar',
    data: {
      labels: sortedIndices.slice(-8).map(idx => importanceLabels[idx]), // Top 8 features
      datasets: [{
        label: 'Feature Weight',
        data: sortedIndices.slice(-8).map(idx => impData[idx]),
        backgroundColor: 'rgba(99, 102, 241, 0.75)',
        borderRadius: 4
      }]
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } }
    }
  });
  
  // (g) Confusion Matrix
  const cm = metrics.cm; // [[tn, fp], [fn, tp]]
  currentCharts.confusion = new Chart(ctxConfusion, {
    type: 'bar',
    data: {
      labels: ['TN', 'FP', 'FN', 'TP'],
      datasets: [{
        label: 'Predictions',
        data: [cm[0][0], cm[0][1], cm[1][0], cm[1][1]],
        backgroundColor: [
          'rgba(244, 63, 94, 0.15)',
          'rgba(244, 63, 94, 0.45)',
          'rgba(16, 185, 129, 0.45)',
          'rgba(16, 185, 129, 0.15)'
        ],
        borderColor: ['var(--danger)', 'var(--danger)', 'var(--success)', 'var(--success)'],
        borderWidth: 1.5,
        borderRadius: 6
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            title: (items) => {
              const labels = [
                'True Negative (Correctly predicted Perished)',
                'False Positive (Incorrectly predicted Survived)',
                'False Negative (Incorrectly predicted Perished)',
                'True Positive (Correctly predicted Survived)'
              ];
              return labels[items[0].dataIndex];
            }
          }
        }
      }
    }
  });

  // (h) Model Curves (ROC / PR curves)
  const datasets = [];
  const colors = {
    'rf': '#8b5cf6',
    'lr': '#6366f1',
    'dt': '#10b981',
    'svm': '#f59e0b',
    'ensemble': '#ec4899'
  };
  const labels = {
    'rf': 'Random Forest',
    'lr': 'Logistic Regression',
    'dt': 'Decision Tree',
    'svm': 'SVM (RBF)',
    'ensemble': 'Ensemble'
  };

  for (const mKey in modelAssets.curves) {
    const points = modelAssets.curves[mKey][curveType];
    datasets.push({
      label: labels[mKey] || mKey.toUpperCase(),
      data: points,
      borderColor: colors[mKey] || '#ccc',
      borderWidth: mKey === activeClassifier ? 2.5 : 1.25,
      pointRadius: 0,
      fill: false,
      tension: 0.1
    });
  }

  // Draw baseline
  if (curveType === 'roc') {
    datasets.push({
      label: 'Random Guess',
      data: [{x:0, y:0}, {x:1, y:1}],
      borderColor: 'rgba(255,255,255,0.2)',
      borderWidth: 1,
      borderDash: [5, 5],
      pointRadius: 0,
      fill: false
    });
  }

  currentCharts.curves = new Chart(ctxCurves, {
    type: 'line',
    data: { datasets: datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: {
          type: 'linear',
          min: 0,
          max: 1.0,
          title: { display: true, text: curveType === 'roc' ? 'False Positive Rate' : 'Recall', color: 'var(--text-muted)' }
        },
        y: {
          min: 0,
          max: 1.0,
          title: { display: true, text: curveType === 'roc' ? 'True Positive Rate' : 'Precision', color: 'var(--text-muted)' }
        }
      },
      plugins: {
        legend: { position: 'bottom', labels: { boxWidth: 10, font: { size: 10 } } }
      }
    }
  });

  // (i) Correlation Heatmap (16x16 matrix)
  const corrMatrix = chartData.correlation || [];
  
  // Render Correlation Heatmap as a bubble chart or simplified grid bubble
  // Since canvas heatmap is complex, we render as a Bubble chart where size/color indicates correlation
  const corrData = [];
  for (let r = 0; r < corrMatrix.length; r++) {
    for (let c = 0; c < corrMatrix[r].length; c++) {
      corrData.push({
        x: c,
        y: r,
        v: corrMatrix[r][c]
      });
    }
  }

  currentCharts.correlation = new Chart(ctxCorrelation, {
    type: 'bubble',
    data: {
      datasets: [{
        data: corrData.map(d => ({
          x: d.x,
          y: d.y,
          r: Math.abs(d.v) * 10 // size based on strength
        })),
        backgroundColor: corrData.map(d => {
          // Green for positive correlation, red for negative
          if (d.v >= 0) return `rgba(16, 185, 129, ${d.v * 0.85 + 0.15})`;
          else return `rgba(244, 63, 94, ${Math.abs(d.v) * 0.85 + 0.15})`;
        })
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: {
          min: -0.5,
          max: 15.5,
          ticks: {
            callback: (val) => importanceLabels[val] || '',
            font: { size: 7 },
            maxRotation: 90,
            minRotation: 90
          },
          grid: { display: false }
        },
        y: {
          min: -0.5,
          max: 15.5,
          ticks: {
            callback: (val) => importanceLabels[val] || '',
            font: { size: 7 }
          },
          grid: { display: false }
        }
      },
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: (item) => {
              const pt = corrData[item.dataIndex];
              const f1 = importanceLabels[pt.y];
              const f2 = importanceLabels[pt.x];
              return `${f1} vs ${f2}: ${pt.v.toFixed(3)}`;
            }
          }
        }
      }
    }
  });

  // (j) Gender survival rates
  const genderEl = document.getElementById('chartGenderSurvival');
  if (genderEl) {
    const gData = chartData.gender_survival || { labels: ['Female', 'Male'], rates: [74.2, 18.9] };
    currentCharts.gender = new Chart(genderEl.getContext('2d'), {
      type: 'bar',
      data: {
        labels: gData.labels,
        datasets: [{
          label: 'Survival %',
          data: gData.rates,
          backgroundColor: ['#e05c7a', '#4a90d9'],
          borderRadius: 6,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: { y: { min: 0, max: 100, ticks: { callback: (v) => v + '%' } } },
        plugins: { legend: { display: false } },
      },
    });
  }

  // (k) Age group survival rates
  const ageRateEl = document.getElementById('chartAgeGroupRates');
  if (ageRateEl) {
    const ag = chartData.age_group_rates || {
      categories: ['Child', 'Teen', 'Adult', 'Senior'],
      rates: [55, 40, 38, 25],
    };
    currentCharts.ageGroupRates = new Chart(ageRateEl.getContext('2d'), {
      type: 'bar',
      data: {
        labels: ag.categories,
        datasets: [{
          label: 'Survival %',
          data: ag.rates,
          backgroundColor: 'rgba(16, 185, 129, 0.75)',
          borderRadius: 6,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        scales: { y: { min: 0, max: 100, ticks: { callback: (v) => v + '%' } } },
        plugins: { legend: { display: false } },
      },
    });
  }

  // (l) Fare distribution histogram
  const fareEl = document.getElementById('chartFareDist');
  if (fareEl && chartData.fares && chartData.fares.length) {
    const fares = chartData.fares;
    const bins = [0, 10, 20, 50, 100, 300, 600];
    const counts = new Array(bins.length - 1).fill(0);
    fares.forEach((f) => {
      for (let i = 0; i < bins.length - 1; i++) {
        if (f >= bins[i] && f < bins[i + 1]) {
          counts[i]++;
          break;
        }
      }
    });
    const labels = bins.slice(0, -1).map((b, i) => `£${b}-${bins[i + 1]}`);
    currentCharts.fareDist = new Chart(fareEl.getContext('2d'), {
      type: 'bar',
      data: {
        labels,
        datasets: [{
          label: 'Passengers',
          data: counts,
          backgroundColor: 'rgba(139, 92, 246, 0.75)',
          borderRadius: 4,
        }],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
      },
    });
  }

  updateModelMetricsDisplay();
}

function renderBatchCharts(survived, perished, classSurvivors, classTotal) {
  if (currentCharts.batchPie) currentCharts.batchPie.destroy();
  if (currentCharts.batchBar) currentCharts.batchBar.destroy();
  
  const ctxPie = document.getElementById('batchChartPie').getContext('2d');
  const ctxBar = document.getElementById('batchChartBar').getContext('2d');
  
  currentCharts.batchPie = new Chart(ctxPie, {
    type: 'doughnut',
    data: {
      labels: ['Survived', 'Perished'],
      datasets: [{
        data: [survived, perished],
        backgroundColor: ['var(--success)', 'var(--danger)'],
        borderWidth: 2,
        borderColor: 'var(--bg-secondary)'
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { position: 'bottom', labels: { color: 'var(--text-main)' } }
      }
    }
  });
  
  const pclassRates = [1, 2, 3].map(c => {
    return classTotal[c] > 0 ? (classSurvivors[c] / classTotal[c]) : 0;
  });
  
  currentCharts.batchBar = new Chart(ctxBar, {
    type: 'bar',
    data: {
      labels: ['1st Class', '2nd Class', '3rd Class'],
      datasets: [{
        label: 'Survival Rate',
        data: pclassRates,
        backgroundColor: 'rgba(99, 102, 241, 0.75)',
        borderRadius: 6
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: {
          min: 0,
          max: 1.0,
          ticks: { callback: (val) => (val * 100) + '%' }
        }
      },
      plugins: { legend: { display: false } }
    }
  });
}

function toggleCurveView(type) {
  curveType = type;
  document.getElementById('btnShowRoc').classList.toggle('active', type === 'roc');
  document.getElementById('btnShowPr').classList.toggle('active', type === 'pr');
  
  if (modelAssets) {
    renderDashboardCharts();
  }
}

function cleanupCharts() {
  for (const key in currentCharts) {
    if (currentCharts[key] && typeof currentCharts[key].destroy === 'function') {
      currentCharts[key].destroy();
    }
  }
  currentCharts = {};
}

// ── 10. ADMIN PORTAL LOGIC ─────────────────────────────────────────────────
async function handleAdminLogin(event) {
  event.preventDefault();
  const u = document.getElementById('adminUsername').value;
  const p = document.getElementById('adminPassword').value;
  
  try {
    const res = await fetch(`${API_BASE}/api/auth/login`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username: u, password: p })
    });
    
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.error || 'Login failed');
    }
    
    const data = await res.json();
    localStorage.setItem('adminToken', data.token);
    isAdminLoggedIn = true;
    checkAdminSession();
    await loadAdminUsers();
    showToast('Logged in as administrator.', 'success');
  } catch (err) {
    alert("Admin login failed: " + err.message);
  }
}

function logoutAdmin() {
  localStorage.removeItem('adminToken');
  isAdminLoggedIn = false;
  checkAdminSession();
  showToast('Logged out of admin console.', 'success');
}

function checkAdminSession() {
  const token = localStorage.getItem('adminToken');
  const authBox = document.getElementById('adminAuthBox');
  const ctrlPanel = document.getElementById('adminControlsPanel');
  
  if (token) {
    isAdminLoggedIn = true;
    if (authBox) authBox.style.display = 'none';
    if (ctrlPanel) ctrlPanel.style.display = 'flex';
    loadAdminUsers();
  } else {
    isAdminLoggedIn = false;
    if (authBox) authBox.style.display = 'block';
    if (ctrlPanel) ctrlPanel.style.display = 'none';
    stopPollingLogs();
  }
}

async function triggerRetraining(event) {
  event.preventDefault();
  
  const folds = parseInt(document.getElementById('trainFolds').value, 10);
  const testSplit = parseFloat(document.getElementById('trainSplit').value);
  const seed = parseInt(document.getElementById('trainSeed').value, 10);
  
  const btn = document.getElementById('btnTriggerTrain');
  btn.disabled = true;
  btn.innerText = "⏳ Retraining in Progress...";
  
  try {
    const res = await fetch(`${API_BASE}/api/admin/train`, {
      method: 'POST',
      headers: { 
        'Content-Type': 'application/json',
        'Authorization': `Bearer ${localStorage.getItem('adminToken')}`
      },
      body: JSON.stringify({ cv_folds: folds, test_split: testSplit, random_state: seed })
    });
    
    if (!res.ok) throw new Error("Could not start retraining");
    showToast('Retraining started! Watching logs...', 'success');
    startPollingLogs();
  } catch (err) {
    alert("Retrain trigger failed: " + err.message);
    btn.disabled = false;
    btn.innerText = "⚡ Run Automated Retraining & Tuning";
  }
}

function startPollingLogs() {
  stopPollingLogs();
  fetchTrainingLogs();
  logPollInterval = setInterval(fetchTrainingLogs, 1500);
}

function stopPollingLogs() {
  if (logPollInterval) {
    clearInterval(logPollInterval);
    logPollInterval = null;
  }
}

async function fetchTrainingLogs() {
  const consoleBox = document.getElementById('logsConsole');
  if (!consoleBox) return;
  
  try {
    const res = await fetch(`${API_BASE}/api/admin/train/status`);
    if (!res.ok) return;
    
    const status = await res.json();
    consoleBox.textContent = status.logs || '[Console] No logs available.';
    consoleBox.scrollTop = consoleBox.scrollHeight; // Auto-scroll
    
    const btn = document.getElementById('btnTriggerTrain');
    if (!status.active && btn && btn.disabled) {
      btn.disabled = false;
      btn.innerText = "⚡ Run Automated Retraining & Tuning";
      stopPollingLogs();
      showToast('Retraining completed successfully!', 'success');
      // Reload assets to pull newly trained models
      await loadAssets();
    }
    
    if (status.active && !logPollInterval) {
      // If server is training (e.g. from page reload), sync polling
      startPollingLogs();
    }
  } catch (err) {
    console.warn('Logs poll failed:', err);
  }
}

// Dataset Upload
async function handleAdminDatasetUpload(event) {
  const file = event.target.files[0];
  if (!file) return;
  
  const reader = new FileReader();
  reader.onload = async (e) => {
    try {
      const csvText = e.target.result;
      const lines = csvText.split(/\r?\n/);
      if (lines.length < 2) throw new Error("CSV has no rows");
      
      const headers = parseCsvRow(lines[0]).map(h => h.trim().toLowerCase());
      
      const idxId = headers.indexOf('passengerid');
      const idxSurvived = headers.indexOf('survived');
      const idxPclass = headers.indexOf('pclass');
      const idxName = headers.indexOf('name');
      const idxSex = headers.indexOf('sex');
      const idxAge = headers.indexOf('age');
      const idxSibSp = headers.indexOf('sibsp');
      const idxParch = headers.indexOf('parch');
      const idxTicket = headers.indexOf('ticket');
      const idxFare = headers.indexOf('fare');
      const idxCabin = headers.indexOf('cabin');
      const idxEmbarked = headers.indexOf('embarked');
      
      if (idxSurvived === -1 || idxPclass === -1 || idxName === -1 || idxSex === -1) {
        throw new Error("Missing required headers. CSV must contain at least: PassengerId, Survived, Pclass, Name, Sex.");
      }
      
      const passengersList = [];
      for (let i = 1; i < lines.length; i++) {
        if (lines[i].trim() === '') continue;
        const cells = parseCsvRow(lines[i]);
        if (cells.length < headers.length) continue;
        
        passengersList.push({
          passengerId: idxId !== -1 ? parseInt(cells[idxId], 10) : i,
          survived: parseInt(cells[idxSurvived], 10),
          pclass: parseInt(cells[idxPclass], 10),
          name: cells[idxName],
          sex: cells[idxSex],
          age: idxAge !== -1 && cells[idxAge] !== '' ? parseFloat(cells[idxAge]) : null,
          sibsp: idxSibSp !== -1 ? parseInt(cells[idxSibSp], 10) : 0,
          parch: idxParch !== -1 ? parseInt(cells[idxParch], 10) : 0,
          ticket: idxTicket !== -1 ? cells[idxTicket] : '',
          fare: idxFare !== -1 && cells[idxFare] !== '' ? parseFloat(cells[idxFare]) : 0,
          cabin: idxCabin !== -1 ? cells[idxCabin] : '',
          embarked: idxEmbarked !== -1 ? cells[idxEmbarked] : 'S'
        });
      }
      
      // Post to upload API
      const res = await fetch(`${API_BASE}/api/admin/upload`, {
        method: 'POST',
        headers: { 
          'Content-Type': 'application/json',
          'Authorization': `Bearer ${localStorage.getItem('adminToken')}`
        },
        body: JSON.stringify({ passengers: passengersList, fileName: file.name })
      });
      
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.error || 'Dataset upload failed');
      }
      
      const data = await res.json();
      showToast(data.message, 'success');
      
      // Reload stats and explorer
      await loadStatsFromApi();
      await fetchExplorerPassengers();
    } catch (err) {
      alert("Error uploading dataset: " + err.message);
    }
  };
  reader.readAsText(file);
  event.target.value = ''; // Reset input
}

async function resetDefaultDataset() {
  if (!confirm('Are you sure you want to clear active datasets and reset to default?')) return;
  try {
    const res = await fetch(`${API_BASE}/api/admin/reset-dataset`, {
      method: 'POST',
      headers: { 'Authorization': `Bearer ${localStorage.getItem('adminToken')}` }
    });
    if (res.ok) {
      showToast('Database reset to defaults.', 'success');
      await loadStatsFromApi();
      await fetchExplorerPassengers();
    }
  } catch (err) {
    showToast('Reset failed.', 'danger');
  }
}

function downloadBackup() {
  window.open(`${API_BASE}/api/admin/backup?token=${localStorage.getItem('adminToken')}`, '_blank');
  showToast('Database backup downloaded.', 'success');
}

async function restoreBackup(event) {
  const file = event.target.files[0];
  if (!file) return;
  
  const reader = new FileReader();
  reader.onload = async (e) => {
    try {
      const backup = JSON.parse(e.target.result);
      const res = await fetch(`${API_BASE}/api/admin/restore`, {
        method: 'POST',
        headers: { 
          'Content-Type': 'application/json',
          'Authorization': `Bearer ${localStorage.getItem('adminToken')}`
        },
        body: JSON.stringify(backup)
      });
      
      if (!res.ok) throw new Error("Restore failed");
      const data = await res.json();
      showToast(data.message, 'success');
      await loadStatsFromApi();
      await fetchExplorerPassengers();
    } catch (err) {
      alert("Backup restore failed: " + err.message);
    }
  };
  reader.readAsText(file);
  event.target.value = ''; // Reset input
}

// ── 11. PASSENGER EXPLORER MODAL (CRUD) ────────────────────────────────────
function openAddPassengerModal() {
  document.getElementById('modalTitle').innerText = "Add New Passenger Record";
  document.getElementById('editPassengerId').value = "";
  document.getElementById('passengerForm').reset();
  
  const modal = document.getElementById('passengerModal');
  modal.style.opacity = '1';
  modal.style.pointerEvents = 'auto';
  document.getElementById('modalCabin').value = "Unknown";
}

async function openEditPassengerModal(id) {
  // Find passenger details from local filtered list
  const p = filteredPassengers.find(x => x._id === id || filteredPassengers.indexOf(x) == id);
  if (!p) {
    alert("Passenger details not loaded.");
    return;
  }
  
  document.getElementById('modalTitle').innerText = `Edit Passenger: ${p.name.split(',')[0]}`;
  document.getElementById('editPassengerId').value = p._id || id;
  
  document.getElementById('modalName').value = p.name;
  document.getElementById('modalPclass').value = p.pclass;
  document.getElementById('modalSex').value = p.sex;
  document.getElementById('modalAge').value = p.age || '';
  document.getElementById('modalFare').value = p.fare;
  document.getElementById('modalSibSp').value = p.sibsp;
  document.getElementById('modalParch').value = p.parch;
  document.getElementById('modalTicket').value = p.ticket || '';
  document.getElementById('modalCabin').value = p.cabin || 'Unknown';
  document.getElementById('modalEmbarked').value = p.embarked || 'S';
  document.getElementById('modalSurvived').value = p.survived;
  
  const modal = document.getElementById('passengerModal');
  modal.style.opacity = '1';
  modal.style.pointerEvents = 'auto';
}

function closePassengerModal() {
  const modal = document.getElementById('passengerModal');
  modal.style.opacity = '0';
  modal.style.pointerEvents = 'none';
}

async function savePassengerForm(event) {
  event.preventDefault();
  const id = document.getElementById('editPassengerId').value;
  
  const payload = {
    name: document.getElementById('modalName').value.trim(),
    pclass: parseInt(document.getElementById('modalPclass').value),
    sex: document.getElementById('modalSex').value,
    age: document.getElementById('modalAge').value !== '' ? parseFloat(document.getElementById('modalAge').value) : null,
    fare: parseFloat(document.getElementById('modalFare').value),
    sibsp: parseInt(document.getElementById('modalSibSp').value),
    parch: parseInt(document.getElementById('modalParch').value),
    ticket: document.getElementById('modalTicket').value.trim(),
    cabin: document.getElementById('modalCabin').value.trim(),
    embarked: document.getElementById('modalEmbarked').value,
    survived: parseInt(document.getElementById('modalSurvived').value)
  };
  
  try {
    let res;
    if (id) {
      // Edit mode (PUT)
      res = await fetch(`${API_BASE}/api/passengers/${id}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
    } else {
      // Add mode (POST)
      // First check duplicate
      const checkRes = await fetch(`${API_BASE}/api/passengers/check-duplicate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: payload.name, age: payload.age, ticket: payload.ticket })
      });
      if (checkRes.ok) {
        const check = await checkRes.json();
        if (check.duplicate) {
          if (!confirm('A passenger with an identical name / age / ticket already exists in the database. Do you want to add anyway?')) {
            return;
          }
        }
      }

      res = await fetch(`${API_BASE}/api/passengers`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload)
      });
    }
    
    if (!res.ok) throw new Error("Failed to save passenger");
    
    showToast(id ? 'Passenger updated!' : 'Passenger added!', 'success');
    closePassengerModal();
    await loadStatsFromApi();
    await fetchExplorerPassengers();
  } catch (err) {
    alert("Save passenger failed: " + err.message);
  }
}

async function deletePassenger(id) {
  if (!apiAvailable) {
    showToast('Offline Mode - Deletion is not supported locally.', 'warning');
    return;
  }
  if (!confirm('Are you sure you want to delete this passenger record?')) return;
  
  try {
    const res = await fetch(`${API_BASE}/api/passengers/${id}`, { method: 'DELETE' });
    if (!res.ok) throw new Error("Delete failed");
    
    showToast('Passenger record deleted.', 'success');
    await loadStatsFromApi();
    await fetchExplorerPassengers();
  } catch (err) {
    alert("Delete failed: " + err.message);
  }
}

// ── 12. MODEL LAB ──────────────────────────────────────────────────────────
const MODEL_LABELS = {
  lr: 'Logistic Regression',
  dt: 'Decision Tree',
  rf: 'Random Forest',
  svm: 'Support Vector Machine',
  ensemble: 'Ensemble (Avg)',
};

function renderModelComparisonTable() {
  const tbody = document.getElementById('modelCompareTableBody');
  if (!tbody || !modelAssets) return;
  const best = modelAssets.best_model;
  const keys = ['lr', 'dt', 'rf', 'svm', 'ensemble'];
  tbody.innerHTML = keys.map((key) => {
    const m = modelAssets.metrics[key];
    if (!m) return '';
    const isBest = key === best;
    return `<tr class="${isBest ? 'best-model-row' : ''}">
      <td><strong>${MODEL_LABELS[key]}</strong>${isBest ? ' <span class="best-tag">BEST</span>' : ''}</td>
      <td>${(m.cv_mean * 100).toFixed(1)}%</td>
      <td>${(m.test_acc * 100).toFixed(1)}%</td>
      <td>${(m.precision * 100).toFixed(1)}%</td>
      <td>${(m.recall * 100).toFixed(1)}%</td>
      <td>${(m.f1 * 100).toFixed(1)}%</td>
      <td>${(m.auc * 100).toFixed(1)}%</td>
      <td><button class="btn-secondary" style="padding:0.35rem 0.65rem;font-size:0.75rem;" onclick="setClassifier('${key}')">Use</button></td>
    </tr>`;
  }).join('');
  updateBestModelKpi();
}

function renderClassificationReport() {
  const box = document.getElementById('classificationReportBox');
  if (!box || !modelAssets) return;
  const m = modelAssets.metrics[activeClassifier];
  const cm = m.cm;
  const tn = cm[0][0];
  const fp = cm[0][1];
  const fn = cm[1][0];
  const tp = cm[1][1];
  const precisionSurvived = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recallSurvived = tp + fn > 0 ? tp / (tp + fn) : 0;
  const precisionDied = tn + fn > 0 ? tn / (tn + fn) : 0;
  const recallDied = tn + fp > 0 ? tn / (tn + fp) : 0;
  box.innerHTML = `
    <table class="classification-table">
      <thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>Support</th></tr></thead>
      <tbody>
        <tr><td>Did Not Survive (0)</td><td>${(precisionDied * 100).toFixed(1)}%</td><td>${(recallDied * 100).toFixed(1)}%</td><td>${(m.f1 * 100).toFixed(1)}%</td><td>${tn + fp}</td></tr>
        <tr><td>Survived (1)</td><td>${(precisionSurvived * 100).toFixed(1)}%</td><td>${(recallSurvived * 100).toFixed(1)}%</td><td>${(m.f1 * 100).toFixed(1)}%</td><td>${tp + fn}</td></tr>
      </tbody>
    </table>
    <p class="card-subtitle" style="margin-top:0.75rem;">Confusion Matrix: TN=${tn}, FP=${fp}, FN=${fn}, TP=${tp} · Model: ${MODEL_LABELS[activeClassifier]}</p>
  `;
}

function renderModelLabImportanceChart() {
  const canvas = document.getElementById('chartModelLabImportance');
  if (!canvas || !modelAssets) return;
  const ctx = canvas.getContext('2d');
  if (currentCharts.modelLabImp) currentCharts.modelLabImp.destroy();
  const labels = ['Class', 'Gender', 'Age', 'Siblings', 'Parents', 'Fare', 'Port', 'Fam Size', 'Alone', 'Title', 'Cabin', 'Deck', 'Fare/Person', 'Age Grp', 'Tkt Grp', 'Fam Type'];
  let imp = [...modelAssets.metrics[activeClassifier].importances];
  if (activeClassifier === 'lr') {
    imp = imp.map((v) => Math.abs(v));
    const sum = imp.reduce((a, b) => a + b, 0);
    imp = imp.map((v) => (sum ? v / sum : 0));
  }
  const sorted = imp.map((v, i) => i).sort((a, b) => imp[b] - imp[a]).slice(0, 10);
  currentCharts.modelLabImp = new Chart(ctx, {
    type: 'bar',
    data: {
      labels: sorted.map((i) => labels[i]),
      datasets: [{ data: sorted.map((i) => imp[i]), backgroundColor: 'rgba(99,102,241,0.8)', borderRadius: 4 }],
    },
    options: { indexAxis: 'y', responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } },
  });
}

// ── 13. REPORTS ────────────────────────────────────────────────────────────
async function exportPredictionsCsv() {
  if (!apiAvailable) {
    showToast('Connect backend to export predictions.', 'warning');
    return;
  }
  const res = await fetch(`${API_BASE}/api/predictions?limit=500`);
  const { predictions } = await res.json();
  if (!predictions.length) {
    showToast('No saved predictions to export.', 'warning');
    return;
  }
  const headers = ['passengerName', 'pclass', 'sex', 'age', 'fare', 'classifier', 'survivalProbability', 'predictedSurvived', 'createdAt'];
  let csv = headers.join(',') + '\n';
  predictions.forEach((p) => {
    csv += headers.map((h) => JSON.stringify(p[h] ?? '')).join(',') + '\n';
  });
  downloadTextFile(csv, 'titanic_saved_predictions.csv', 'text/csv');
  showToast('Predictions CSV downloaded.', 'success');
}

function downloadTextFile(content, filename, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

function generatePdfFromHtml(html, filename) {
  if (typeof html2pdf === 'undefined') {
    showToast('PDF library not loaded.', 'danger');
    return;
  }
  const el = document.createElement('div');
  el.innerHTML = html;
  el.style.padding = '24px';
  el.style.background = '#fff';
  el.style.color = '#111';
  html2pdf().set({ margin: 10, filename, html2canvas: { scale: 2 } }).from(el).save();
}

function generatePredictionPdfReport() {
  const html = `<h1>Titanic Prediction Report</h1><p>Generated: ${new Date().toLocaleString()}</p>
    <p>Model: ${MODEL_LABELS[activeClassifier]}</p>
    <p>Last probability: ${(lastPredictionProb * 100).toFixed(1)}%</p>
    <p>Passenger: ${document.getElementById('input_PassengerName')?.value || 'N/A'}</p>`;
  generatePdfFromHtml(html, 'titanic_prediction_report.pdf');
  document.getElementById('reportPreviewArea').innerHTML = html;
}

function generateModelPerformancePdf() {
  if (!modelAssets) return;
  let rows = '';
  ['lr', 'dt', 'rf', 'svm', 'ensemble'].forEach((k) => {
    const m = modelAssets.metrics[k];
    rows += `<tr><td>${MODEL_LABELS[k]}</td><td>${(m.test_acc * 100).toFixed(1)}%</td><td>${(m.auc * 100).toFixed(1)}%</td><td>${(m.f1 * 100).toFixed(1)}%</td></tr>`;
  });
  const html = `<h1>Model Performance Report</h1><p>Best model: ${modelAssets.best_model}</p>
    <table border="1" cellpadding="6"><tr><th>Model</th><th>Accuracy</th><th>AUC</th><th>F1</th></tr>${rows}</table>`;
  generatePdfFromHtml(html, 'titanic_model_performance.pdf');
  document.getElementById('reportPreviewArea').innerHTML = html;
}

function generateDataAnalysisPdf() {
  const total = document.getElementById('kpiTotal')?.innerText || '—';
  const rate = document.getElementById('kpiSurvivalRate')?.innerText || '—';
  const html = `<h1>Data Analysis Report</h1><p>Total passengers: ${total}</p><p>Overall survival rate: ${rate}</p>
    <p>Outliers (age/fare IQR): documented in preprocessing pipeline.</p>`;
  generatePdfFromHtml(html, 'titanic_data_analysis.pdf');
  document.getElementById('reportPreviewArea').innerHTML = html;
}

function exportDashboardChartPng() {
  const canvas = document.getElementById('chartClassSex');
  if (!canvas) return;
  const link = document.createElement('a');
  link.download = 'titanic_dashboard_chart.png';
  link.href = canvas.toDataURL('image/png');
  link.click();
  showToast('Chart exported as PNG.', 'success');
}

// ── 14. SYSTEM MODULES ─────────────────────────────────────────────────────
function renderSystemModules() {
  const grid = document.getElementById('systemModulesGrid');
  if (!grid) return;
  const modules = [
    { name: 'Data Collection', desc: 'Load Titanic CSV, MongoDB passenger records, and admin dataset uploads.', icon: '📥' },
    { name: 'Data Preprocessing', desc: 'Missing values, cleaning, encoding, scaling, outliers, duplicates.', icon: '🧹' },
    { name: 'Feature Engineering', desc: 'Family size, title, deck, fare/person, age groups, ticket groups.', icon: '⚙️' },
    { name: 'Model Training', desc: 'LR, DT, RF, SVM with grid-search, cross-validation, hyperparameter tuning.', icon: '🧠' },
    { name: 'Prediction', desc: 'Real-time survival probability, confidence, batch CSV inference.', icon: '🎯' },
    { name: 'Evaluation', desc: 'Accuracy, precision, recall, F1, confusion matrix, ROC-AUC, PR curves.', icon: '📊' },
    { name: 'Visualization', desc: 'Gender/class/age/fare charts, heatmaps, feature importance graphs.', icon: '📈' },
    { name: 'Report Generation', desc: 'CSV downloads, PDF reports, chart PNG exports.', icon: '📄' },
    { name: 'Administration', desc: 'Users, datasets, retraining, logs, backup & restore.', icon: '🔐' },
  ];
  grid.innerHTML = modules.map((m) => `
    <div class="module-card">
      <div class="module-icon">${m.icon}</div>
      <h3>${m.name}</h3>
      <p>${m.desc}</p>
    </div>
  `).join('');
}

// ── 15. ADMIN USER MANAGEMENT ──────────────────────────────────────────────
async function loadAdminUsers() {
  const list = document.getElementById('adminUsersList');
  if (!list || !isAdminLoggedIn) return;
  try {
    const res = await fetch(`${API_BASE}/api/auth/users`);
    if (!res.ok) return;
    const { users } = await res.json();
    list.innerHTML = users.length
      ? users.map((u) => `<li class="admin-user-item"><span>${u.username} <small>(${u.role})</small></span>
          <button class="btn-secondary" style="padding:0.25rem 0.5rem;font-size:0.7rem;" onclick="deleteAdminUser('${u._id}')">Remove</button></li>`).join('')
      : '<li class="history-empty">No users found.</li>';
  } catch (err) {
    console.warn(err);
  }
}

async function createAdminUser(event) {
  event.preventDefault();
  const username = document.getElementById('newUsername').value.trim();
  const password = document.getElementById('newUserPassword').value;
  try {
    const res = await fetch(`${API_BASE}/api/auth/users`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username, password, role: 'admin' }),
    });
    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.error || 'Failed');
    }
    showToast('User created.', 'success');
    document.getElementById('addUserForm').reset();
    await loadAdminUsers();
  } catch (err) {
    alert(err.message);
  }
}

async function deleteAdminUser(id) {
  if (!confirm('Delete this user?')) return;
  const res = await fetch(`${API_BASE}/api/auth/users/${id}`, { method: 'DELETE' });
  if (res.ok) {
    showToast('User removed.', 'success');
    await loadAdminUsers();
  }
}
