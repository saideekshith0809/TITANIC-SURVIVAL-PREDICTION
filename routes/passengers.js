const express = require('express');
const Passenger = require('../models/Passenger');

const router = express.Router();

// 1. GET ALL PASSENGERS WITH FILTERING & PAGINATION
router.get('/', async (req, res, next) => {
  try {
    const page = Math.max(1, parseInt(req.query.page, 10) || 1);
    const limit = Math.min(100, Math.max(1, parseInt(req.query.limit, 10) || 10));
    const search = (req.query.search || '').trim();
    const pclass = req.query.pclass;
    const sex = req.query.sex;
    const survived = req.query.survived;

    const filter = {};

    if (search) {
      filter.$or = [
        { name: { $regex: search, $options: 'i' } },
        { ticket: { $regex: search, $options: 'i' } },
        { cabin: { $regex: search, $options: 'i' } }
      ];
    }
    if (pclass && pclass !== 'all') {
      filter.pclass = parseInt(pclass, 10);
    }
    if (sex && sex !== 'all') {
      filter.sex = sex.toLowerCase();
    }
    if (survived !== undefined && survived !== 'all' && survived !== '') {
      filter.survived = parseInt(survived, 10);
    }

    const [passengers, total] = await Promise.all([
      Passenger.find(filter)
        .sort({ passengerId: 1, name: 1 })
        .skip((page - 1) * limit)
        .limit(limit)
        .lean(),
      Passenger.countDocuments(filter),
    ]);

    res.json({
      passengers,
      pagination: {
        page,
        limit,
        total,
        totalPages: Math.ceil(total / limit) || 1,
      },
    });
  } catch (err) {
    next(err);
  }
});

// 2. STATS ENDPOINT (SIMPLE)
router.get('/stats', async (req, res, next) => {
  try {
    const [total, survivedCount, femaleStats, maleStats] = await Promise.all([
      Passenger.countDocuments(),
      Passenger.countDocuments({ survived: 1 }),
      Passenger.aggregate([
        { $match: { sex: 'female' } },
        {
          $group: {
            _id: null,
            total: { $sum: 1 },
            survived: { $sum: '$survived' },
          },
        },
      ]),
      Passenger.aggregate([
        { $match: { sex: 'male' } },
        {
          $group: {
            _id: null,
            total: { $sum: 1 },
            survived: { $sum: '$survived' },
          },
        },
      ]),
    ]);

    const female = femaleStats[0] || { total: 0, survived: 0 };
    const male = maleStats[0] || { total: 0, survived: 0 };

    res.json({
      total: total || 891,
      survivalRate: total ? (survivedCount / total) * 100 : 38.4,
      femaleSurvivalRate: female.total ? (female.survived / female.total) * 100 : 74.2,
      maleSurvivalRate: male.total ? (male.survived / male.total) * 100 : 18.9,
      source: total > 0 ? 'database' : 'defaults',
    });
  } catch (err) {
    next(err);
  }
});

// 3. EXTENDED AGGREGATIONS FOR CHARTS
router.get('/stats/extended', async (req, res, next) => {
  try {
    const total = await Passenger.countDocuments();
    if (total === 0) {
      return res.json({ empty: true });
    }

    const [
      classSexAgg,
      ageGroupAgg,
      portAgg,
      familySizeAgg,
      pclassDist,
      fareDistribution,
      duplicateCount,
      outlierCount
    ] = await Promise.all([
      // Survival by class and sex
      Passenger.aggregate([
        {
          $group: {
            _id: { pclass: '$pclass', sex: '$sex' },
            total: { $sum: 1 },
            survived: { $sum: '$survived' },
          }
        }
      ]),
      // Survival by age group
      Passenger.aggregate([
        {
          $project: {
            survived: 1,
            ageGroup: {
              $cond: [
                { $lt: ['$age', 12] }, 'Child',
                {
                  $cond: [
                    { $lt: ['$age', 18] }, 'Teen',
                    { $cond: [{ $lt: ['$age', 60] }, 'Adult', 'Senior'] }
                  ]
                }
              ]
            }
          }
        },
        {
          $group: {
            _id: '$ageGroup',
            total: { $sum: 1 },
            survived: { $sum: '$survived' }
          }
        }
      ]),
      // Survival by Embarkation Port
      Passenger.aggregate([
        {
          $group: {
            _id: '$embarked',
            total: { $sum: 1 },
            survived: { $sum: '$survived' }
          }
        }
      ]),
      // Family Size vs Survival
      Passenger.aggregate([
        {
          $project: {
            survived: 1,
            familySize: { $add: ['$sibsp', '$parch', 1] }
          }
        },
        {
          $group: {
            _id: '$familySize',
            total: { $sum: 1 },
            survived: { $sum: '$survived' }
          }
        },
        { $sort: { _id: 1 } }
      ]),
      // Pclass Distribution
      Passenger.aggregate([
        {
          $group: {
            _id: '$pclass',
            count: { $sum: 1 }
          }
        },
        { $sort: { _id: 1 } }
      ]),
      // Fare Stats for analysis (all non-null fares)
      Passenger.find({ fare: { $exists: true } }).select('fare').lean(),
      // Count duplicate records (identical name, age, ticket)
      Passenger.aggregate([
        {
          $group: {
            _id: { name: '$name', age: '$age', ticket: '$ticket' },
            count: { $sum: 1 }
          }
        },
        { $match: { count: { $gt: 1 } } },
        { $count: 'duplicates' }
      ]),
      // Outlier calculation: simple check (Age > 65 or Fare > 100)
      Passenger.countDocuments({
        $or: [
          { fare: { $gt: 100 } },
          { age: { $gt: 65 } }
        ]
      })
    ]);

    // Format Class-Sex
    const classSexMap = {
      1: { male: 0, female: 0 },
      2: { male: 0, female: 0 },
      3: { male: 0, female: 0 }
    };
    classSexAgg.forEach(item => {
      const { pclass, sex } = item._id;
      if (classSexMap[pclass]) {
        classSexMap[pclass][sex] = item.total ? (item.survived / item.total) : 0;
      }
    });

    const formattedClassSex = {
      categories: ['1st Class', '2nd Class', '3rd Class'],
      female: [classSexMap[1].female, classSexMap[2].female, classSexMap[3].female],
      male: [classSexMap[1].male, classSexMap[2].male, classSexMap[3].male],
    };

    // Format Age Groups
    const ageGroupOrder = ['Child', 'Teen', 'Adult', 'Senior'];
    const ageMap = { Child: { survived: 0, total: 0 }, Teen: { survived: 0, total: 0 }, Adult: { survived: 0, total: 0 }, Senior: { survived: 0, total: 0 } };
    ageGroupAgg.forEach(item => {
      if (ageMap[item._id]) {
        ageMap[item._id] = { survived: item.survived, total: item.total };
      }
    });
    const formattedAgeSurvival = {
      categories: ageGroupOrder,
      survived: ageGroupOrder.map(cat => ageMap[cat].survived),
      died: ageGroupOrder.map(cat => ageMap[cat].total - ageMap[cat].survived)
    };

    // Format Ports
    // Port mappings: C -> Cherbourg, Q -> Queenstown, S -> Southampton
    const portNameMap = { C: 'Cherbourg', Q: 'Queenstown', S: 'Southampton' };
    const formattedPorts = {
      labels: [],
      rates: [],
      counts: []
    };
    portAgg.forEach(item => {
      if (item._id) {
        formattedPorts.labels.push(portNameMap[item._id] || item._id);
        formattedPorts.rates.push(item.total ? (item.survived / item.total) * 100 : 0);
        formattedPorts.counts.push(item.total);
      }
    });

    // Format Family Sizes
    const formattedFamily = {
      sizes: familySizeAgg.map(item => item._id),
      rates: familySizeAgg.map(item => item.total ? (item.survived / item.total) * 100 : 0),
      counts: familySizeAgg.map(item => item.total)
    };

    // Format Pclass Distribution
    const formattedPclassDist = {
      labels: pclassDist.map(item => `${item._id} Class`),
      counts: pclassDist.map(item => item.count)
    };

    // Fares list for boxplot
    const fares = fareDistribution.map(f => f.fare).sort((a,b)=>a-b);

    const [survivedCount, femaleStats, maleStats] = await Promise.all([
      Passenger.countDocuments({ survived: 1 }),
      Passenger.aggregate([
        { $match: { sex: 'female' } },
        { $group: { _id: null, total: { $sum: 1 }, survived: { $sum: '$survived' } } },
      ]),
      Passenger.aggregate([
        { $match: { sex: 'male' } },
        { $group: { _id: null, total: { $sum: 1 }, survived: { $sum: '$survived' } } },
      ]),
    ]);

    const female = femaleStats[0] || { total: 0, survived: 0 };
    const male = maleStats[0] || { total: 0, survived: 0 };

    const genderSurvival = {
      labels: ['Female', 'Male'],
      rates: [
        female.total ? (female.survived / female.total) * 100 : 0,
        male.total ? (male.survived / male.total) * 100 : 0,
      ],
    };

    const ageGroupRates = {
      categories: ageGroupOrder,
      rates: ageGroupOrder.map((cat) => {
        const t = ageMap[cat].total;
        return t ? (ageMap[cat].survived / t) * 100 : 0;
      }),
    };

    res.json({
      total,
      survivalRate: total ? (survivedCount / total) * 100 : 0,
      femaleSurvivalRate: female.total ? (female.survived / female.total) * 100 : 0,
      maleSurvivalRate: male.total ? (male.survived / male.total) * 100 : 0,
      class_sex: formattedClassSex,
      age_dist: formattedAgeSurvival,
      age_group_rates: ageGroupRates,
      gender_survival: genderSurvival,
      ports: formattedPorts,
      family: formattedFamily,
      pclass_dist: formattedPclassDist,
      fares,
      duplicatesCount: duplicateCount[0]?.duplicates || 0,
      outliersCount: outlierCount,
    });
  } catch (err) {
    next(err);
  }
});

// 4. CHECK IF PASSENGER EXISTS (DUPLICATE DETECTOR)
router.post('/check-duplicate', async (req, res, next) => {
  try {
    const { name, age, ticket } = req.body;
    if (!name) return res.status(400).json({ error: 'Name is required' });
    
    const query = { name: { $regex: new RegExp('^' + name.trim() + '$', 'i') } };
    if (age != null) query.age = age;
    if (ticket) query.ticket = ticket.trim();

    const exists = await Passenger.findOne(query).lean();
    res.json({ duplicate: !!exists, passenger: exists });
  } catch (err) {
    next(err);
  }
});

// 5. CREATE PASSENGER (POST /)
router.post('/', async (req, res, next) => {
  try {
    const { name, pclass, sex, age, sibsp, parch, ticket, fare, cabin, embarked, survived } = req.body;

    if (!name || pclass == null || !sex || survived == null) {
      return res.status(400).json({ error: 'Missing required passenger fields.' });
    }

    // Get max passengerId to increment
    const lastPassenger = await Passenger.findOne().sort({ passengerId: -1 }).lean();
    const nextId = lastPassenger && lastPassenger.passengerId ? lastPassenger.passengerId + 1 : 1000;

    const passenger = await Passenger.create({
      passengerId: nextId,
      name,
      pclass: parseInt(pclass, 10),
      sex,
      age: age != null && age !== '' ? parseFloat(age) : null,
      sibsp: sibsp != null ? parseInt(sibsp, 10) : 0,
      parch: parch != null ? parseInt(parch, 10) : 0,
      ticket: ticket || '',
      fare: fare != null && fare !== '' ? parseFloat(fare) : 0,
      cabin: cabin || '',
      embarked: embarked || 'S',
      survived: parseInt(survived, 10)
    });

    res.status(201).json({ success: true, passenger });
  } catch (err) {
    next(err);
  }
});

// 6. UPDATE PASSENGER (PUT /:id)
router.put('/:id', async (req, res, next) => {
  try {
    const { id } = req.params;
    const { name, pclass, sex, age, sibsp, parch, ticket, fare, cabin, embarked, survived } = req.body;

    const passenger = await Passenger.findByIdAndUpdate(
      id,
      {
        name,
        pclass: pclass != null ? parseInt(pclass, 10) : undefined,
        sex,
        age: age != null && age !== '' ? parseFloat(age) : null,
        sibsp: sibsp != null ? parseInt(sibsp, 10) : undefined,
        parch: parch != null ? parseInt(parch, 10) : undefined,
        ticket,
        fare: fare != null && fare !== '' ? parseFloat(fare) : undefined,
        cabin,
        embarked,
        survived: survived != null ? parseInt(survived, 10) : undefined
      },
      { new: true, runValidators: true }
    );

    if (!passenger) {
      return res.status(404).json({ error: 'Passenger not found' });
    }

    res.json({ success: true, passenger });
  } catch (err) {
    next(err);
  }
});

// 7. DELETE PASSENGER (DELETE /:id)
router.delete('/:id', async (req, res, next) => {
  try {
    const { id } = req.params;
    const passenger = await Passenger.findByIdAndDelete(id);
    if (!passenger) {
      return res.status(404).json({ error: 'Passenger not found' });
    }
    res.json({ success: true, message: 'Passenger deleted successfully' });
  } catch (err) {
    next(err);
  }
});

module.exports = router;
