const fs = require('fs');
const path = require('path');
const Passenger = require('../models/Passenger');

async function seedPassengersIfEmpty() {
  const count = await Passenger.countDocuments();
  if (count > 0) {
    console.log(`Database already has ${count} passengers — skipping seed.`);
    return count;
  }

  const samplePath = path.join(__dirname, '..', 'passengers_sample.json');
  if (!fs.existsSync(samplePath)) {
    console.warn('passengers_sample.json not found — cannot seed database.');
    return 0;
  }

  const passengers = JSON.parse(fs.readFileSync(samplePath, 'utf-8'));
  await Passenger.insertMany(passengers);
  console.log(`Seeded ${passengers.length} passengers into MongoDB.`);
  return passengers.length;
}

module.exports = { seedPassengersIfEmpty };
