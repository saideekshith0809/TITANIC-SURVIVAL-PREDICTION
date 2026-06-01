const mongoose = require('mongoose');

const predictionSchema = new mongoose.Schema(
  {
    passengerId: { type: Number, default: null },
    passengerName: { type: String, default: null },
    pclass: { type: Number, required: true },
    sex: { type: Number, required: true },
    age: { type: Number, required: true },
    sibsp: { type: Number, default: 0 },
    parch: { type: Number, default: 0 },
    ticket: { type: String, default: '' },
    fare: { type: Number, required: true },
    cabin: { type: String, default: '' },
    embarked: { type: Number, required: true },
    classifier: { type: String, enum: ['rf', 'lr', 'dt', 'svm', 'ensemble'], default: 'rf' },
    survivalProbability: { type: Number, required: true, min: 0, max: 1 },
    predictedSurvived: { type: Boolean, required: true },
  },
  { timestamps: true }
);

module.exports = mongoose.model('Prediction', predictionSchema);
