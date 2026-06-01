require('dotenv').config();

const mongoose = require('mongoose');
const Passenger = require('../models/Passenger');
const { connectDatabase } = require('../config/database');
const { seedPassengersIfEmpty } = require('../utils/seed');

async function run() {
  await connectDatabase();
  const existing = await Passenger.countDocuments();
  if (existing > 0) {
    console.log(`Clearing ${existing} existing passengers before re-seed...`);
    await Passenger.deleteMany({});
  }
  const count = await seedPassengersIfEmpty();
  console.log(`Done. ${count} passengers in database.`);
  await mongoose.disconnect();
}

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
