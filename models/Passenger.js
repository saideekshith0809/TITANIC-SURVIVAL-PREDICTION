const mongoose = require('mongoose');

const passengerSchema = new mongoose.Schema(
  {
    passengerId: { type: Number, unique: true, sparse: true },
    name: { type: String, required: true, trim: true },
    pclass: { type: Number, required: true, min: 1, max: 3 },
    sex: { type: String, enum: ['male', 'female'], required: true },
    age: { type: Number, default: null },
    sibsp: { type: Number, default: 0 },
    parch: { type: Number, default: 0 },
    ticket: { type: String, trim: true, default: '' },
    fare: { type: Number, default: 0 },
    cabin: { type: String, trim: true, default: '' },
    embarked: { type: String, enum: ['C', 'Q', 'S'], default: 'S' },
    survived: { type: Number, enum: [0, 1], required: true },
  },
  { timestamps: true }
);

passengerSchema.index({ name: 'text', ticket: 'text', cabin: 'text' });
passengerSchema.index({ pclass: 1, sex: 1, survived: 1 });
// `passengerId` already has a unique index defined in the schema field options.

module.exports = mongoose.model('Passenger', passengerSchema);
