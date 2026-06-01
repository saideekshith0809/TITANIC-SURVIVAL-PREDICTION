const fs = require('fs');

// Load serialized assets
const assets = JSON.parse(fs.readFileSync('model_assets.json', 'utf8'));

// Replicate scaling logic
function getScaledFeatures(rawX, scaler) {
  return rawX.map((val, idx) => (val - scaler.mean[idx]) / scaler.scale[idx]);
}

// Replicate Decision Tree evaluation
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

// Replicate Decision Tree prediction
function predictDecisionTree(tree, scaledX) {
  return evaluateTreeNode(tree, scaledX);
}

// Replicate Random Forest prediction
function predictRandomForest(forest, scaledX) {
  let sum = 0;
  for (let i = 0; i < forest.length; i++) {
    sum += evaluateTreeNode(forest[i], scaledX);
  }
  return sum / forest.length;
}

// Replicate Logistic Regression prediction
function predictLogisticRegression(lr, scaledX) {
  let z = lr.intercept;
  for (let i = 0; i < scaledX.length; i++) {
    z += lr.coef[i] * scaledX[i];
  }
  return 1 / (1 + Math.exp(-z));
}

// Replicate Support Vector Machine (RBF Kernel + Platt Scaling)
function predictSVM(svm, scaledX) {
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
  
  // Platt scaling calibration: P(y=1|x) = 1 / (1 + exp(probA * dec_func + probB))
  return 1 / (1 + Math.exp(svm.probA * sum + svm.probB));
}

// Replicate Ensemble prediction
function predictEnsemble(assets, scaledX) {
  const lr = predictLogisticRegression(assets.models.lr, scaledX);
  const dt = predictDecisionTree(assets.models.dt, scaledX);
  const rf = predictRandomForest(assets.models.rf, scaledX);
  const svm = predictSVM(assets.models.svm, scaledX);
  return (lr + dt + rf + svm) / 4;
}

// Test cases (raw inputs of length 16):
// ['pclass', 'sex', 'age', 'sibsp', 'parch', 'fare', 'embarked',
//  'family_size', 'is_alone', 'title', 'has_cabin', 'deck',
//  'fare_per_person', 'age_group', 'ticket_group_size', 'family_type']
// Let's create realistic preprocessed rows for testing
const testCases = [
  {
    name: "Passenger 1 (Braund: 3rd Class, Male, 22y, 1 SibSp, 0 Parch, Fare 7.25, Embarked S)",
    // family_size=2, alone=0, title=0 (Mr), has_cabin=0, deck=0 (U), fare_per_person=3.625, age_group=2 (Adult), ticket_size=1, family_type=1 (Small)
    features: [3, 1, 22, 1, 0, 7.25, 2, 2, 0, 0, 0, 0, 3.625, 2, 1, 1]
  },
  {
    name: "Passenger 2 (Cumings: 1st Class, Female, 38y, 1 SibSp, 0 Parch, Fare 71.2833, Embarked C)",
    // family_size=2, alone=0, title=2 (Mrs), has_cabin=1, deck=3 (C), fare_per_person=35.64, age_group=2 (Adult), ticket_size=1, family_type=1 (Small)
    features: [1, 0, 38, 1, 0, 71.2833, 0, 2, 0, 2, 1, 3, 35.6416, 2, 1, 1]
  },
  {
    name: "Passenger 3 (Child: 3rd Class, Male, 4y, 4 SibSp, 1 Parch, Fare 29.125, Embarked Q)",
    // family_size=6, alone=0, title=3 (Master), has_cabin=0, deck=0 (U), fare_per_person=4.85, age_group=0 (Child), ticket_size=1, family_type=2 (Large)
    features: [3, 1, 4, 4, 1, 29.125, 1, 6, 0, 3, 0, 0, 4.8541, 0, 1, 2]
  }
];

console.log("=== RUNNING JS INFERENCE VERIFICATION ===");
testCases.forEach((tc, idx) => {
  const scaledX = getScaledFeatures(tc.features, assets.scaler);
  const lrProb = predictLogisticRegression(assets.models.lr, scaledX);
  const dtProb = predictDecisionTree(assets.models.dt, scaledX);
  const rfProb = predictRandomForest(assets.models.rf, scaledX);
  const svmProb = predictSVM(assets.models.svm, scaledX);
  const ensProb = predictEnsemble(assets, scaledX);
  
  console.log(`\nTest Case ${idx + 1}: ${tc.name}`);
  console.log(`- Scaled inputs: [${scaledX.map(v => v.toFixed(3)).join(', ')}]`);
  console.log(`- Logistic Regression Prob: ${(lrProb * 100).toFixed(4)}%`);
  console.log(`- Decision Tree Prob:        ${(dtProb * 100).toFixed(4)}%`);
  console.log(`- Random Forest Prob:        ${(rfProb * 100).toFixed(4)}%`);
  console.log(`- SVM Prob:                  ${(svmProb * 100).toFixed(4)}%`);
  console.log(`- Ensemble Prob:             ${(ensProb * 100).toFixed(4)}%`);
});
console.log("\nInference verification code completed!");
