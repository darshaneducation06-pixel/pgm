# Module 1: Introduction to Probabilistic Graphical Models (PGM)
## CEDLC5044 - Department Level Elective - Semester V
### AI/ML/DL Category - Group D

---

## Table of Contents
1. [Course Overview](#course-overview)
2. [Prerequisites](#prerequisites)
3. [Probability Concepts](#probability-concepts)
4. [Types of Experiments](#types-of-experiments)
5. [Probability Definitions and Concepts](#probability-definitions-and-concepts)
6. [Event Spaces](#event-spaces)
7. [Interpretations of Probability](#interpretations-of-probability)
8. [Methods of Assigning Probabilities](#methods-of-assigning-probabilities)
9. [Probability Axioms](#probability-axioms)
10. [Conditional Probability](#conditional-probability)
11. [Joint Probability](#joint-probability)
12. [Distributions](#distributions)
13. [Random Variables](#random-variables)
14. [Graph Theory Fundamentals](#graph-theory-fundamentals)
15. [Probabilistic Graphical Models](#probabilistic-graphical-models)
16. [Bayesian Networks](#bayesian-networks)
17. [Markov Networks](#markov-networks)
18. [Hidden Markov Models](#hidden-markov-models)
19. [Why Probability in AI/ML](#why-probability-in-aiml)
20. [Explainable AI (XAI)](#explainable-ai-xai)

---

## Course Overview

**Course Code:** CEDLC5044  
**Category:** Department Level Elective - 1  
**Subject Group:** AI / ML / DL  
**Semester:** V  
**Credits:** 4

### Learning Objectives
- Understand the mathematical foundations of probabilistic graphical models
- Learn to represent complex distributions using graphs
- Apply PGMs to real-world problems in AI, ML, and diagnosis systems
- Develop skills in probabilistic reasoning and inference
- Master Bayesian networks, Markov networks, and HMMs

---

## Prerequisites

### 1. **Probability Concepts**
   - Basic probability theory
   - Understanding of random events
   - Fundamental probability rules
   - Conditional probability concepts

### 2. **Graph Theory**
   - Graph structures and terminology
   - Directed and undirected graphs
   - Graph algorithms (BFS, DFS)
   - Path finding and connectivity

### 3. **Discrete Structures**
   - Set theory
   - Logic and propositional calculus
   - Mathematical notation and symbols

---

## Probability Concepts

### Definition of Probability

**Probability** is the degree of confidence that an event of an uncertain nature will occur.

It is a mathematical measure that quantifies uncertainty and can be used to describe:
- Weather events: "There is a 30% chance of rain today"
- Sports outcomes: "Team India has a 70% probability of winning"
- Academic performance: "If you study hard, the probability of getting good marks is high"

### Key Rules of Probability

**Fundamental Rule:** All probabilities for mutually exclusive and exhaustive events must sum to 1.

**Example of Common Mistake:**
- ❌ Wrong: P(Win) = 0.7 and P(Lose) = 0.8 (Sum = 1.5, which is impossible!)
- ✅ Correct: P(Win) = 0.7 and P(Lose) = 0.3 (Sum = 1.0)

### Probability Range

**All probabilities must satisfy:**
- **P(α) ≥ 0** - Probability is never negative
- **0 ≤ P(α) ≤ 1** - Probability lies between 0 and 1 (inclusive)
- **P(α) = 0** - Event will definitely NOT occur
- **P(α) = 1** - Event will definitely occur
- **0 < P(α) < 1** - Event may or may not occur

---

## Types of Experiments

### 1. Deterministic Experiment

**Definition:** An experiment that, when repeated under identical conditions, produces the same outcome every time.

**Characteristics:**
- Outcome is predictable and certain
- No randomness involved
- Result is predetermined

**Example:**
- A coin with two heads (both sides are heads)
- Every toss will always result in heads
- There's no uncertainty

**Real-world Examples:**
- Mathematical calculations (2 + 2 always equals 4)
- Physical laws (water always boils at 100°C at sea level)
- Mechanical processes with perfect machines

### 2. Random or Probabilistic Experiment

**Definition:** An experiment that, when repeated under identical conditions, does not produce the same outcome every time, but the outcome comes from a known set of possible outcomes.

**Characteristics:**
- Outcome is unpredictable
- Multiple possible outcomes exist
- We can enumerate all possible outcomes
- Each repetition may give a different result

**Example:**
- Tossing a fair coin with head and tail
  - When tossed, the output is random
  - But only two types of outcomes are possible: either heads or tails
  - We know the outcome will be one of these two

**Real-world Examples:**
- Rolling a die: outcome is one of {1, 2, 3, 4, 5, 6}
- Drawing a card from a deck: outcome is one of 52 possibilities
- Weather: tomorrow's weather is uncertain but within known possibilities
- Medical outcomes: patient recovery is uncertain but we know possible outcomes

**Key Difference:** 
- **Deterministic:** Same input → Same output (100% certain)
- **Probabilistic:** Same input → Different outputs (uncertain, but known possibilities)

---

## Probability Definitions and Concepts

### Terminology Reference Table

| Term | Meaning | Example |
|------|---------|---------|
| **Experiment** | An action or process with uncertain outcome | Rolling a die, tossing a coin |
| **Sample Space (S)** | Set of all possible outcomes | {1, 2, 3, 4, 5, 6} for a die |
| **Event** | Subset of sample space | Getting an even number {2, 4, 6} |
| **Random Variable (RV)** | A variable whose value is determined by outcome | X = result of die roll |
| **Probability** | A value between 0 and 1 showing likelihood | P(X=3) = 1/6 ≈ 0.167 |

---

## Event Spaces

### Understanding Event Spaces

An **event space** is the collection of all possible subsets (power set) of the sample space.

#### Example 1: Fair Coin Flip

**Problem:** What is the probability of getting heads in just 1 flip of a fair coin?

**Solution Steps:**

**Step 1:** List all possible subsets of sample space
- All possible subsets = {{}, {H}, {T}, {H,T}}
  - {} = empty set (no outcome)
  - {H} = heads only
  - {T} = tails only
  - {H,T} = both heads and tails

**Step 2:** Apply constraints (mutual exclusivity)
- Heads and tails cannot appear simultaneously (mutually exclusive)
- Therefore, {H,T} is impossible: P({H,T}) = 0
- We cannot get "nothing" as outcome
- Therefore, {} is impossible: P({}) = 0

**Step 3:** Identify valid outcomes
- Only 2 valid possibilities: {H} or {T}
- Each is equally likely for a fair coin

**Step 4:** Calculate probabilities
- P({}) = 0 (impossible)
- P({H,T}) = 0 (impossible)
- P({H}) = 0.5 or 1/2 (50%)
- P({T}) = 0.5 or 1/2 (50%)

**Verification:** P({H}) + P({T}) = 0.5 + 0.5 = 1.0 ✓

### Key Properties of Event Spaces

1. **Exhaustive:** Every possible outcome is included
2. **Mutually Exclusive:** No two outcomes can occur simultaneously
3. **Complete:** The probability of all events sums to 1

---

## Interpretations of Probability

There are three main ways to interpret and understand probability:

### 1. Frequentist Interpretation

#### Definition

The frequentist interpretation views probabilities as **frequencies of events**. Specifically:
- Probability = the fraction of times an event occurs if we repeat the experiment indefinitely
- Formally: P(α) = lim(n→∞) [frequency of α in first n trials]

#### Characteristics
- Based on **empirical observation** and **historical data**
- "Objective" probability derived from actual experiments
- Gives probabilities a tangible, real-world meaning
- More common in science and engineering

#### Mathematical Formula

For an event α occurring in a large number of trials:
```
P(α) = (Number of times α occurred) / (Total number of trials)
```

#### Detailed Example: Die Rolling

**Scenario:** What is P(α) where α = {1, 3, 5} (odd numbers)?

**Understanding:**
- Roll a fair die repeatedly
- Record outcomes
- Calculate proportion of times odd numbers appear
- As number of rolls increases, this proportion approaches 0.3 (the true probability)

**Mathematical Limit:**
- First roll: 1 is odd → 1/1 = 1.0
- First 2 rolls: if got 1,2 → only 1 is odd → 1/2 = 0.5
- First 100 rolls: if 32 are odd → 32/100 = 0.32
- First 1000 rolls: if 301 are odd → 301/1000 = 0.301
- First n rolls: (number of odd) / n → 0.3 as n → ∞

**Formula for this example:**
```
P({1,3,5}) = 0.3
```

This means: If we roll the die indefinitely, approximately 30% of rolls will be 1, 3, or 5.

#### Real-World Applications of Frequentist Probability

**1. Quality Control in Manufacturing**
- **Problem:** Determine probability of defect in production
- **Method:** Inspect sample of 1,000 manufactured items
- **Result:** 50 items are defective
- **Calculated Probability:** P(defect) = 50/1000 = 0.05 or 5%
- **Interpretation:** 5% of production is expected to be defective

**2. Medical Trials**
- **Problem:** Estimate effectiveness of a new drug
- **Method:** Administer drug to 200 patients
- **Result:** 180 patients recover
- **Calculated Probability:** P(recovery) = 180/200 = 0.9 or 90%
- **Interpretation:** The drug has a 90% recovery rate

**3. Weather Forecasting**
- **Problem:** Predict probability of rain
- **Method:** Observe weather over past 30 days
- **Result:** It rained on 9 days
- **Calculated Probability:** P(rain) = 9/30 = 0.3 or 30%
- **Interpretation:** On any given day, expect 30% chance of rain

**4. Sports Analytics**
- **Problem:** Calculate probability of team winning
- **Method:** Analyze historical game records
- **Result:** Team won 70 out of 100 games
- **Calculated Probability:** P(win) = 70/100 = 0.7 or 70%
- **Interpretation:** Team is expected to win 70% of games

#### Python Implementation: Coin Toss Simulation

```python
import numpy as np
import matplotlib.pyplot as plt

# Define the number of trials
num_trials = 10000

# Simulate coin tosses (1 for heads, 0 for tails)
coin_tosses = np.random.randint(0, 2, num_trials)

# Calculate cumulative sum of heads
cumulative_heads = np.cumsum(coin_tosses)

# Calculate relative frequency of heads for each trial number
relative_frequency_heads = cumulative_heads / np.arange(1, num_trials + 1)

# Plot the convergence to true probability
plt.figure(figsize=(10, 6))
plt.plot(relative_frequency_heads, label='Relative Frequency of Heads', linewidth=1)
plt.axhline(y=0.5, color='r', linestyle='--', label='True Probability of Heads (0.5)', linewidth=2)
plt.xlabel('Number of Trials')
plt.ylabel('Relative Frequency')
plt.title('Frequentist Interpretation: Convergence to True Probability')
plt.legend()
plt.grid(True, alpha=0.3)
plt.ylim([0.3, 0.7])
plt.show()

# Print sample results
print(f"After 100 trials: {relative_frequency_heads[99]:.4f}")
print(f"After 1000 trials: {relative_frequency_heads[999]:.4f}")
print(f"After 10000 trials: {relative_frequency_heads[9999]:.4f}")
```

**What This Shows:**
- Initially, the relative frequency fluctuates widely
- As trials increase, the relative frequency stabilizes
- By 10,000 trials, it converges very close to 0.5 (the true probability)
- This demonstrates the **Law of Large Numbers**

#### Sports Dataset Example

**Indian Cricket Player Statistics - Frequentist Approach**

```python
import pandas as pd

# Sample cricket data
cricket_data = {
    'player_name': ['Virat Kohli', 'Virat Kohli', 'Virat Kohli', ...],
    'match_id': [1, 2, 3, ...],
    'runs_scored': [70, 42, 97, ...],
    'balls_faced': [71, 51, 98, ...],
    'fours': [16, 6, 9, ...],
    'sixes': [7, 5, 4, ...]
}

df = pd.read_csv('indian_cricket_player_stats.csv')
player_data = df[df['player_name'] == 'Rohit Sharma']

# Calculate frequencies
total_runs = player_data['runs_scored'].sum()
total_balls = player_data['balls_faced'].sum()
batting_average = player_data['runs_scored'].mean()
strike_rate = (total_runs / total_balls) * 100

# Expected output:
# Player: Rohit Sharma
# Total Runs: 1843
# Total Balls Faced: 2056
# Batting Average: 92.15
# Strike Rate: 89.64
# Total Fours: 201
# Total Sixes: 89
```

**Frequentist Interpretation:** Based on historical data of 7 matches, Rohit Sharma's probability of scoring is approximately 92.15 runs per innings, with a 89.64% strike rate.

#### Advantages of Frequentist Interpretation

1. **Tangible Reality:** Probabilities have real meaning based on observable phenomena
2. **Easy to Verify:** We can check by repeating experiments
3. **Intuitive:** Easy to understand and explain to non-mathematicians
4. **Practical:** Works well for physical systems like dice, coins, and sports

#### Limitations of Frequentist Interpretation

1. **Requires Repetition:** Cannot directly apply to one-time events (e.g., "probability of a specific eclipse")
2. **Convergence Time:** May need infinite repetitions for convergence (impractical)
3. **Definition Issues:** What if we can't repeat an experiment identically?

---

### 2. Subjective Interpretation (Bayesian Probability)

#### Definition

The subjective interpretation views probabilities as **degrees of personal belief** about the likelihood of an event.

**Key Principle:** P(α) = 0.3 represents **your personal degree of belief** that event α will occur, not an objective frequency.

#### Characteristics
- Based on **personal judgment, experience, and expertise**
- Can apply to **one-time events** (unlike frequentist)
- Probabilities **vary from person to person**
- Beliefs **change as new information is obtained**
- More common in AI, decision-making, and medical diagnosis

#### The Betting Game Explanation

**Concept:** A rational person's probabilities should satisfy probability rules. If they don't, you could construct a series of bets that would guarantee them a loss.

**Example Scenario:**
- Someone believes P(Rain) = 0.3, P(No Rain) = 0.8 (sum = 1.1, which is impossible!)
- This violates probability axioms
- An opponent can make a series of bets such that:
  - If it rains, you lose money
  - If it doesn't rain, you also lose money
  - You're guaranteed to lose no matter what happens!
- Therefore, a rational person must assign probabilities that satisfy P(Rain) + P(No Rain) = 1.0

**Key Point:** The argument goes that rational people, to avoid guaranteed losses, must assign probabilities that follow probability rules.

#### Real-World Examples of Subjective Probability

**1. Medical Diagnosis**
```
Doctor Assessment:
- Patient has fever and sore throat
- Doctor says: "I believe P(Strep Throat) = 0.7 or 70%"
- This is based on:
  * Experience with similar patients
  * Medical knowledge
  * Current symptoms
- Before test: subjective belief 70%
- After test: belief updated with test results
```

**2. Weather Prediction**
```
Meteorologist's Judgment:
- Looking at current weather patterns, humidity, pressure
- Meteorologist assigns: P(Rain tomorrow) = 0.6 or 60%
- This is NOT from frequency but from:
  * Years of experience
  * Understanding of atmospheric physics
  * Current sensor readings
  * Personal expertise
```

**3. Business Decisions**
```
Entrepreneur's Belief:
- Considering market conditions, competitor analysis, team strength
- Entrepreneur believes: P(Startup Success) = 0.4 or 40%
- This is subjective because:
  * No identical scenario to repeat
  * Based on expertise and judgment
  * Different investors might assign different probabilities
```

**4. Sports Predictions**
```
Sports Analyst's Judgment:
- Considering team form, player injuries, venue conditions
- Analyst predicts: P(Team India wins) = 0.65 or 65%
- This is subjective because:
  * Based on expertise and analysis
  * Can't replay the exact same match
  * Different analysts may disagree
```

#### How Subjective Probability Differs

| Aspect | Frequentist | Subjective |
|--------|------------|-----------|
| **Source** | Historical data/frequency | Personal belief/judgment |
| **Basis** | Empirical observation | Experience and expertise |
| **One-time events** | Cannot apply | Can apply |
| **Changes with information** | No (fixed by frequency) | Yes (updated with new evidence) |
| **Varies by person** | No (objective) | Yes (depends on belief) |
| **When to use** | Repeatable events | One-time or rare events |

#### Connection to Bayesian Networks

This interpretation is fundamental to **Bayesian Networks** because:
- We assign **prior beliefs** P(A) based on our subjective assessment
- We **update our beliefs** with new evidence using Bayes' theorem
- Result is **posterior belief** P(A | Evidence)

This is the core of probabilistic reasoning in AI systems.

---

### 3. Classical Interpretation

#### Definition

Classical probability is based on the assumption that each outcome in a sample space is **equally likely** to occur.

**Formula:**
```
P(E) = (Number of favorable outcomes) / (Total number of possible outcomes)
P(E) = nE / n
```

#### Conditions for Classical Probability
1. All outcomes in sample space must be **equally likely**
2. Sample space must be **finite**
3. We must be able to **enumerate all outcomes**

#### Example 1: Rolling a Fair Die

**Problem:** What is P(rolling a 4)?

**Solution:**
- Sample Space: {1, 2, 3, 4, 5, 6}
- Total possible outcomes: n = 6
- Favorable outcomes (rolling 4): nE = 1
- **Classical Probability:** P(E) = 1/6 ≈ 0.167 or 16.7%

**Why it works:** Each face of a fair die has equal probability

#### Example 2: Drawing from a Deck of Cards

**Problem:** What is P(drawing a King)?

**Solution:**
- Sample Space: 52 cards
- Total possible outcomes: n = 52
- Favorable outcomes (Kings): nE = 4 (one in each suit)
- **Classical Probability:** P(King) = 4/52 = 1/13 ≈ 0.077 or 7.7%

#### Advantages
- Simple to apply when all outcomes are equally likely
- Works well for games of chance
- Easy to calculate mathematically

#### Limitations
- Assumes equal likelihood (not always true)
- Cannot be applied if outcomes are not equally likely
- Requires finite sample space

---

## Methods of Assigning Probabilities

There are three main ways to assign probabilities to events:

### 1. Classical Method

**Definition:** Assigning probabilities based on the assumption that each outcome in a sample space is equally likely.

**When to Use:**
- Games of chance (dice, cards, coins)
- Symmetric situations
- When there's no reason to favor one outcome over another

**Formula:** P(E) = nE / n

**Strengths:**
- Simple and intuitive
- No need for experimentation
- Works perfectly for symmetric situations

**Weaknesses:**
- Only valid when outcomes are equally likely
- Cannot determine "equally likely" without additional information

---

### 2. Relative Frequency Method

**Definition:** Assigning probabilities based on experimentation or historical data.

**When to Use:**
- When actual frequency data is available
- Repeatable experiments
- Real-world observations

**Formula:** P(E) = nE / N
where:
- nE = number of times event E occurred
- N = total number of trials/observations

**Example:**
```
Coin Toss Experiment:
- Tossed 100 times
- Got heads 45 times
- P(Heads) = 45/100 = 0.45

Note: This differs slightly from theoretical 0.5 due to:
- Finite sample size
- Random variation
- Will converge to 0.5 with more trials
```

**Strengths:**
- Based on actual data
- Adaptive to real situations
- Accounts for biased coins/dice

**Weaknesses:**
- Requires many trials for accuracy
- Subject to sampling variation
- Only as good as the data collected

---

### 3. Subjective/Bayesian Method

**Definition:** Assigning probabilities based on personal judgment, prior knowledge, and belief.

**When to Use:**
- One-time events (cannot repeat)
- Expert opinion needed
- Limited historical data
- Diagnosis and prediction tasks

**Example:**
```
Disease Diagnosis:
- Doctor examines symptoms
- Reviews medical literature
- Considers patient history
- Assigns: P(Disease) = 0.35
- This is subjective judgment, not from frequency
```

**Method for Assigning:**
1. Consider all available information
2. Use domain expertise
3. Reference similar past cases
4. Account for uncertainty
5. Assign degree of belief (0 to 1)

**Strengths:**
- Can handle unique situations
- Incorporates expert knowledge
- Flexible and practical

**Weaknesses:**
- Varies by person
- Influenced by biases
- Hard to validate objectively

---

## Probability Axioms (Kolmogorov Axioms)

Developed by Andrey Kolmogorov in 1933, these are the **fundamental rules** that all probability assignments must satisfy.

### Axiom 1: Non-negativity

**Statement:** The probability of any event is non-negative.

**Mathematical Form:**
```
P(A) ≥ 0
```

**Meaning:**
- Probability can never be negative
- Minimum probability is 0 (impossible event)
- All probabilities are greater than or equal to zero

**Examples:**
- ✓ P(A) = 0.5 (valid)
- ✓ P(A) = 0 (valid - impossible event)
- ✗ P(A) = -0.3 (invalid - violates axiom)

---

### Axiom 2: Normalization (Unit Measure)

**Statement:** The probability of the entire sample space is 1.

**Mathematical Form:**
```
P(S) = 1
```

where S is the sample space (all possible outcomes).

**Meaning:**
- One of the possible outcomes must occur
- The sample space is exhaustive
- Probability of "something happening" is certainty (1)

**Example - Coin Flip:**
```
Sample Space: S = {H, T}
P(S) = P(H ∪ T) = 1

This means:
P(Heads) + P(Tails) = 1
0.5 + 0.5 = 1 ✓
```

**Example - Die Roll:**
```
Sample Space: S = {1, 2, 3, 4, 5, 6}
P(S) = P(1) + P(2) + ... + P(6) = 1
1/6 + 1/6 + 1/6 + 1/6 + 1/6 + 1/6 = 6/6 = 1 ✓
```

---

### Axiom 3: Additivity (For Disjoint Events)

**Statement:** For any two mutually exclusive events, the probability of their union equals the sum of their individual probabilities.

**Mathematical Form:**
```
If A ∩ B = ∅ (events are mutually exclusive)
Then P(A ∪ B) = P(A) + P(B)
```

**Meaning:**
- When two events cannot happen simultaneously
- The probability of "A or B" is the sum of individual probabilities
- This extends to multiple mutually exclusive events

**Example 1 - Die Roll:**
```
Event A: Rolling an even number {2, 4, 6}
Event B: Rolling an odd number {1, 3, 5}

These are mutually exclusive (can't be both even and odd)

P(A) = 3/6 = 0.5
P(B) = 3/6 = 0.5
P(A ∪ B) = P(A) + P(B) = 0.5 + 0.5 = 1

This makes sense: P(even or odd) = P(any number) = 1 ✓
```

**Example 2 - Colored Balls:**
```
Bag contains:
- 7 red balls
- 12 blue balls  
- 4 green balls
Total: 23 balls

Event A: Drawing red ball → P(A) = 7/23
Event B: Drawing blue ball → P(B) = 12/23
Event C: Drawing green ball → P(C) = 4/23

These are mutually exclusive.

P(red or blue) = P(A) + P(B) = 7/23 + 12/23 = 19/23 ✓
```

**Generalization (Multiple Events):**
```
For mutually exclusive events A₁, A₂, ..., Aₙ:

P(A₁ ∪ A₂ ∪ ... ∪ Aₙ) = P(A₁) + P(A₂) + ... + P(Aₙ)
```

**When Events Are NOT Mutually Exclusive (General Addition Rule):**
```
If events can occur together:
P(A ∪ B) = P(A) + P(B) - P(A ∩ B)

The P(A ∩ B) term prevents double-counting overlap.
```

---

## Conditional Probability

### Definition

**Conditional Probability** is the probability of an event occurring given that another event has already occurred.

**Notation:** P(B|A)

**Read as:** "Probability of B given A"

**Meaning:** The probability that event B will occur, given that event A has already occurred.

### Mathematical Formula

```
P(B|A) = P(A ∩ B) / P(A)

where:
- P(A ∩ B) = probability of both A and B occurring
- P(A) = probability of A (must be > 0)
- P(B|A) = conditional probability of B given A
```

**Rearranged Form (General Multiplication Rule):**
```
P(A ∩ B) = P(A) × P(B|A)
```

### Intuitive Understanding

**Conceptual View:**
- Originally, the sample space is all possible outcomes
- When we're told "A has occurred", we **restrict** the sample space to outcomes where A is true
- P(B|A) = probability of B within this restricted space

**Visual Analogy:**
```
Original Sample Space: All 100 students
Restricted Space (given A): 60 female students
P(Studying Probability | Female) = (Female AND Studying) / (All Female)
```

### Detailed Example: Student Survey

**Contingency Table of Students by Gender and Political Views:**

| Gender | Liberal | Moderate | Conservative | Total |
|--------|---------|----------|--------------|-------|
| Female | 30 | 24 | 23 | 77 |
| Male | 20 | 13 | 27 | 60 |
| **Total** | **50** | **37** | **50** | **137** |

**Marginal Probabilities:**
- P(Female) = 77/137 ≈ 0.562 or 56.2%
- P(Male) = 60/137 ≈ 0.438 or 43.8%
- P(Liberal) = 50/137 ≈ 0.365 or 36.5%

**Question:** What is P(Moderate | Female)?
- "Probability that a student has moderate political views, given that the student is female?"

**Solution:**
```
Step 1: Identify restricted sample space
- Given: Female students
- Sample size: 77

Step 2: Find favorable outcomes
- Females with moderate views: 24

Step 3: Apply conditional probability formula
P(Moderate | Female) = 24/77 ≈ 0.311 or 31.1%

Alternative method using formula:
P(Moderate | Female) = P(Moderate ∩ Female) / P(Female)
                     = (24/137) / (77/137)
                     = 24/77
                     ≈ 0.311 ✓
```

**Interpretation:** Among female students, 31.1% have moderate political views.

### Independence and Conditional Probability

**Definition of Independence:**
Two events A and B are **independent** if the occurrence of A does not affect the probability of B.

**Condition for Independence:**
```
Events A and B are independent if and only if:
P(B|A) = P(B)

This means:
Knowing that A occurred doesn't change probability of B
```

**Example - Coin Tosses:**
```
First toss: Got heads
Question: Does this affect the second toss?

P(Heads on 2nd | Heads on 1st) = P(Heads on 2nd) = 0.5

The tosses are independent!
Each toss is unaffected by previous results.
```

**Example - Dependent Events (Colored Balls):**
```
Bag contains: 3 Red, 2 Blue

First draw: Got Red (not replaced)
Bag now: 2 Red, 2 Blue

P(Red on 2nd | Red on 1st) = 2/4 = 0.5
P(Red on 2nd) = 3/5 = 0.6

These are NOT equal, so events are dependent.
Removing the first red ball changed probabilities for second draw.
```

---

## Joint Probability

### Definition

**Joint Probability** is the probability that two or more events occur together simultaneously.

**Notation:** P(A ∩ B) or P(A, B)

**Read as:** "Probability of A and B" or "Probability of A and B occurring together"

### Mathematical Formula

```
P(A ∩ B) = P(A) × P(B|A)    [General form]
```

For **independent events:**
```
P(A ∩ B) = P(A) × P(B)      [If A and B are independent]
```

### Detailed Examples

**Example 1: Multiplication Rule with Independent Events**

**Scenario:** American Automobile Association Survey
- 60% of AAA members made airline reservations last year
- Two members are selected at random
- Find: P(Both made reservations)

**Solution:**
```
Let R₁ = first member made reservations
Let R₂ = second member made reservations

Events are independent (selection of one doesn't affect other).

P(R₁ ∩ R₂) = P(R₁) × P(R₂)
            = 0.6 × 0.6
            = 0.36 or 36%

Interpretation: 36% chance that both selected members made reservations.
```

**Example 2: Dependent Events**

**Scenario:** Drawing colored balls (without replacement)
- Bag has: 3 red, 2 blue, 5 green (total 10)
- Find: P(1st red AND 2nd red)

**Solution:**
```
First draw: Red
P(1st Red) = 3/10

After removing red ball:
Bag now has: 2 red, 2 blue, 5 green (total 9)

Second draw: Red (given 1st was red)
P(2nd Red | 1st Red) = 2/9

Joint probability:
P(1st Red ∩ 2nd Red) = P(1st Red) × P(2nd Red | 1st Red)
                      = (3/10) × (2/9)
                      = 6/90
                      = 1/15 ≈ 0.067 or 6.7%
```

### Real-World Application: Customer Purchase

**Scenario - Grocery Store Analysis:**

```
Joint Probability: P(Customer visits AND Customer buys dairy)
- Out of 500 customers tracked
- 300 visited the store
- 200 bought dairy products
- 120 both visited and bought dairy

Joint Probability = 120/500 = 0.24 or 24%

Interpretation: 24% of all customer records show both visit and dairy purchase.
```

**Simulating Customer Dairy Purchases:**

```python
import numpy as np
import matplotlib.pyplot as plt

# Simulate 500 customers
# Assume 60% probability of buying dairy
customers = np.random.choice(['Dairy', 'No Dairy'], size=500, p=[0.6, 0.4])

# Count dairy buyers
dairy_count = np.sum(customers == 'Dairy')

print(f"Estimated P(Dairy Buyer): {dairy_count / 500:.2f}")

# Visualize with pie chart
labels, counts = np.unique(customers, return_counts=True)
plt.pie(counts, labels=labels, autopct='%1.1f%%')
plt.title("Customer Dairy Purchase Simulation")
plt.show()
```

---

## Distributions

### What Are Probability Distributions?

**Definition:** Probability distributions are mathematical functions that describe the likelihood of different outcomes in a random experiment.

**Characteristics:**
- Shows how probability is "distributed" over possible outcomes
- Completely specifies the probability model
- Different types for discrete vs. continuous variables
- Essential for modeling and analyzing data

### Types of Distributions

Distributions are classified based on whether the random variable is **discrete** or **continuous**:

1. **Discrete Probability Distributions** - for countable outcomes
   - Binomial Distribution
   - Poisson Distribution
   - Uniform Distribution (discrete)

2. **Continuous Probability Distributions** - for uncountable outcomes
   - Normal Distribution
   - Exponential Distribution
   - Uniform Distribution (continuous)

---

### 1. Normal Distribution (Gaussian Distribution)

**Definition:** The normal distribution is characterized by a **bell-shaped curve symmetric around its mean**. It is one of the most important distributions in statistics.

**Mathematical Formula (PDF):**
```
f(x) = (1/√(2πσ²)) × exp(-(x-μ)²/(2σ²))

where:
- μ (mu) = mean (center of distribution)
- σ (sigma) = standard deviation (measure of spread)
- σ² = variance
```

**Properties:**
- **Symmetric:** Mirror image around the mean
- **Bell-shaped:** Most values near mean, fewer at extremes
- **Unimodal:** Single peak at the mean
- **Defined by two parameters:** Mean (μ) and standard deviation (σ)

**68-95-99.7 Rule (Empirical Rule):**
```
- 68% of data falls within 1 standard deviation of mean (μ ± σ)
- 95% of data falls within 2 standard deviations (μ ± 2σ)
- 99.7% of data falls within 3 standard deviations (μ ± 3σ)
```

**Real-World Examples:**
- **Heights of people:** Average height is center, few very tall or short
- **IQ scores:** Mean 100, most people clustered around this
- **Measurement errors:** Systematic errors often normally distributed
- **Test scores:** Grades in large classes often approximate normal distribution
- **Weight of products:** Manufactured items have standard weight with variation

**Applications:**
- Statistical hypothesis testing
- Confidence interval calculation
- Quality control and process management
- Risk assessment in finance
- Natural phenomenon modeling

---

### 2. Binomial Distribution

**Definition:** The binomial distribution describes the **number of successes in a fixed number of independent trials**, where each trial has only two possible outcomes: success or failure.

**Mathematical Formula (PMF):**
```
P(X = k) = C(n,k) × p^k × (1-p)^(n-k)

where:
- n = number of trials
- k = number of successes desired
- p = probability of success on each trial
- C(n,k) = combinations = n! / (k!(n-k)!)
- (1-p) = probability of failure
```

**Conditions for Binomial Distribution:**
1. Fixed number of trials (n)
2. Each trial is independent
3. Two possible outcomes per trial (success/failure)
4. Probability of success is constant for all trials

**Examples:**
- **Coin tosses:** "Number of heads in 10 tosses"
  - n = 10, p = 0.5 (assuming fair coin)
  - What is P(exactly 7 heads)?

- **Die rolls:** "Number of 6s in 20 rolls"
  - n = 20, p = 1/6 ≈ 0.167
  - What is P(exactly 3 sixes)?

- **Quality control:** "Defective items in batch of 100"
  - n = 100, p = defect probability
  - What is P(exactly 5 defective)?

**Real-World Applications:**
- Quality control: number of defective products
- Genetics: number of offspring with certain trait
- Finance: number of successful investments
- Medical: number of positive test results in population
- Sports: number of goals scored in games

**Expected Value (Mean):**
```
E[X] = n × p

Example: If you toss a fair coin 20 times,
Expected heads = 20 × 0.5 = 10 heads
```

---

### 3. Poisson Distribution

**Definition:** The Poisson distribution models the **number of events occurring in a fixed interval of time or space**, where events occur independently at a constant average rate.

**Mathematical Formula (PMF):**
```
P(X = k) = (λ^k × e^(-λ)) / k!

where:
- λ (lambda) = average rate (expected number of events)
- e ≈ 2.71828 (Euler's number)
- k! = k factorial
- k = number of events
```

**Characteristics:**
- Models **rare events** in a fixed interval
- Events occur **independently**
- At **constant average rate**
- Only parameter is λ (lambda)

**Real-World Examples:**
- **Telecommunications:** Number of phone calls per hour at customer service
- **Email:** Number of emails received in an hour
- **Traffic:** Number of cars passing a point per minute
- **Insurance:** Number of claims per month
- **Astronomy:** Number of stars in a region
- **Biology:** Number of mutations in DNA sequence
- **Defects:** Number of defects per unit length of material

**Practical Example:**
```
Helpdesk Analysis:
- Average: 5 calls per hour
- λ = 5
- What is P(exactly 0 calls in an hour)?

P(X=0) = (5^0 × e^(-5)) / 0!
       = (1 × 0.00673) / 1
       ≈ 0.0067 or 0.67%

Interpretation: Less than 1% chance of zero calls in an hour.
```

**When to Use Poisson:**
- Interval is fixed (time or space)
- Events are independent
- Average rate is known
- Rare events in large population

---

### 4. Exponential Distribution

**Definition:** The exponential distribution describes the **time between consecutive events** in a Poisson process (where events occur at constant rate).

**Mathematical Formula (PDF):**
```
f(x) = λ × e^(-λx)  for x ≥ 0

where:
- λ = rate parameter (same as Poisson)
- x = time/distance
```

**Relationship to Poisson:**
- If events follow Poisson process with rate λ
- Then time between events follows exponential with rate λ

**Real-World Examples:**
- **Customer service:** Time until next customer arrival
- **Equipment failure:** Time until equipment breaks down
- **Radioactive decay:** Time until atom decays
- **Waiting times:** Time in queue at service
- **Reliability engineering:** Component lifetime

**Example:**
```
Library Checkout Counter:
- Average: 2 customers per minute (Poisson)
- What is time until next customer?
- λ = 2

Expected time = 1/λ = 1/2 = 0.5 minutes = 30 seconds

This is the average waiting time for the next customer.
```

**Properties:**
- **Memoryless:** Past waiting time doesn't affect future waiting
- **Skewed right:** Most times short, few times very long
- Only parameter is λ

---

### 5. Uniform Distribution

**Definition:** The uniform distribution assigns **equal probability to all outcomes within a specified range**.

**For Discrete Uniform:**
```
P(X = k) = 1/n

where n = number of possible outcomes

Example: Fair die
P(X = any number from 1 to 6) = 1/6
```

**For Continuous Uniform:**
```
f(x) = 1/(b-a)  for a ≤ x ≤ b

where:
- a = lower bound
- b = upper bound
- (b-a) = range
```

**Real-World Examples:**
- **Fair die:** Each outcome has probability 1/6
- **Random selection:** Choosing random number between 1 and 10
- **Lottery:** Each ticket has equal chance
- **Simulation:** Generating random initial values
- **Cryptography:** Random number generation

**Properties:**
- All outcomes equally likely
- No outcome more probable than another
- Simplest distribution

---

### Comparison and Quiz: Key Distributions

**Quiz Questions for Practice:**

1. **Uniform Distribution:**
   - Q: What is the probability of getting any specific number when rolling a fair 6-sided die?
   - A: 1/6 ≈ 0.1667 or 16.67%
   - Why: Each outcome is equally likely

2. **Normal Distribution:**
   - Q: What percentage of data falls within 1 standard deviation in a normal distribution?
   - A: Approximately 68%
   - Why: Empirical rule property

3. **Binomial Distribution:**
   - Q: What is the expected number of heads in 20 tosses of a fair coin?
   - A: 10 (using E[X] = n × p = 20 × 0.5)
   - Why: Formula for binomial expectation

4. **Poisson Distribution:**
   - Q: If the average number of emails per hour is 5, what is the probability of receiving exactly 0 emails in an hour?
   - A: P(X=0) = e^(-5) ≈ 0.0067 or 0.67%
   - Why: Poisson formula with λ=5

5. **Exponential Distribution:**
   - Q: If λ = 2 (events per minute), what is the probability that the next event occurs after 1.5 minutes?
   - A: P(X > 1.5) = e^(-2 × 1.5) ≈ 0.0498 or 4.98%
   - Why: Tail probability of exponential distribution

---

## Random Variables

### Definition

A **random variable** is a function that assigns numerical values to the outcomes of a random experiment.

**In other words:** For each outcome of an experiment, the random variable gives a specific number.

**Notation:** Usually denoted by capital letters: X, Y, Z

**Example:**
```
Coin Toss:
- Outcome "Heads" → X = 1
- Outcome "Tails" → X = 0
- X is the random variable
```

### Types of Random Variables

#### 1. Discrete Random Variables

**Definition:** A random variable that can take only a **finite number of values or countably infinite values**.

**Characteristics:**
- Takes specific, isolated values
- Can enumerate all possible values
- Often represent counts or categories
- Each value has a non-zero probability

**Examples:**
- **Number of heads in 5 coin tosses:** X ∈ {0, 1, 2, 3, 4, 5}
- **Number of students in class:** X ∈ {0, 1, 2, ..., 30}
- **Number of defective items in batch of 100:** X ∈ {0, 1, 2, ..., 100}
- **Number of calls per hour:** X ∈ {0, 1, 2, 3, ...}

**Probability Distribution:**
- For discrete variables, we use **Probability Mass Function (PMF)**
- Denoted: P(X = k) or f(k)
- Specifies probability for each possible value

**Example PMF - Fair Die:**
```
X = outcome of rolling a die
P(X = 1) = 1/6
P(X = 2) = 1/6
P(X = 3) = 1/6
P(X = 4) = 1/6
P(X = 5) = 1/6
P(X = 6) = 1/6

Sum = 1 ✓
```

#### 2. Continuous Random Variables

**Definition:** A random variable that can take **any value within a given range** (infinite number of values).

**Characteristics:**
- Takes any value in an interval
- Cannot enumerate all values
- Often represent measurements
- Individual points have zero probability

**Examples:**
- **Height of a person:** X ∈ [0, ∞)
- **Temperature:** X ∈ [-100°C, 100°C]
- **Time until equipment failure:** X ∈ [0, ∞)
- **Weight:** X ∈ [0, ∞)
- **Voltage:** X ∈ [-5V, 5V]

**Probability Distribution:**
- For continuous variables, we use **Probability Density Function (PDF)**
- Denoted: f(x)
- Area under curve between two points = probability

**Relationship - PDF vs PMF:**
```
For discrete: P(X = k) has meaning
For continuous: P(X = k) = 0 (single point has zero probability)
                P(a < X < b) = ∫[a to b] f(x)dx (area under curve)
```

**Fundamental Integral Property:**
```
∫[-∞ to ∞] f(x)dx = 1

Total area under PDF curve = 1 (certainty)
```

---

### Functions Associated with Random Variables

#### 1. Probability Mass Function (PMF) - for Discrete RVs

**Definition:** For a discrete random variable X, the PMF is:
```
p(x) = P(X = x)

Gives the probability that X equals a specific value x.
```

**Properties:**
- p(x) ≥ 0 for all x
- Σ p(x) = 1 (sum over all possible values)

**Example:**
```
Coin toss 3 times, X = number of heads
P(X = 0) = 1/8    (TTT)
P(X = 1) = 3/8    (HTT, THT, TTH)
P(X = 2) = 3/8    (HHT, HTH, THH)
P(X = 3) = 1/8    (HHH)

Sum = 1/8 + 3/8 + 3/8 + 1/8 = 1 ✓
```

#### 2. Probability Density Function (PDF) - for Continuous RVs

**Definition:** For a continuous random variable X, the PDF is:
```
f(x) ≥ 0

The probability is calculated as area under curve:
P(a < X < b) = ∫[a to b] f(x)dx
```

**Properties:**
- f(x) ≥ 0 for all x
- ∫[-∞ to ∞] f(x)dx = 1 (total area = 1)

**Note:** For continuous variables, P(X = c) = 0 for any single value c.

**Example - Normal Distribution:**
```
f(x) = (1/√(2πσ²)) × exp(-(x-μ)²/(2σ²))

P(160 cm < Height < 170 cm) = ∫[160 to 170] f(x)dx
```

#### 3. Cumulative Distribution Function (CDF)

**Definition:** The CDF gives the probability that X is less than or equal to a value x.

**For Discrete:**
```
F(x) = P(X ≤ x) = Σ P(X = k) for k ≤ x
```

**For Continuous:**
```
F(x) = P(X ≤ x) = ∫[-∞ to x] f(t)dt
```

**Properties:**
- F(x) is non-decreasing
- F(-∞) = 0 (starts at 0)
- F(+∞) = 1 (ends at 1)
- P(a < X ≤ b) = F(b) - F(a)

**Example:**
```
Coin toss 3 times, X = number of heads

F(0) = P(X ≤ 0) = P(X = 0) = 1/8
F(1) = P(X ≤ 1) = P(X = 0) + P(X = 1) = 1/8 + 3/8 = 4/8
F(2) = P(X ≤ 2) = 1/8 + 3/8 + 3/8 = 7/8
F(3) = P(X ≤ 3) = 1/8 + 3/8 + 3/8 + 1/8 = 1
```

---

### Expectation and Variance

#### Expectation (Mean)

**Definition:** The expectation or mean is the **long-run average value** of the random variable.

**For Discrete:**
```
E[X] = Σ x × P(X = x)

Sum: each value multiplied by its probability
```

**For Continuous:**
```
E[X] = ∫ x × f(x)dx

Integral: each value weighted by its probability density
```

**Notation:** E[X], μ, or ⟨X⟩

**Properties:**
- Linear: E[aX + b] = aE[X] + b
- Expectation of constant: E[c] = c

**Example - Coin Toss Payoff:**
```
Game: Heads = win $10, Tails = lose $5

E[Payoff] = $10 × P(H) + (-$5) × P(T)
          = $10 × 0.5 + (-$5) × 0.5
          = $5 - $2.50
          = $2.50

On average, you win $2.50 per game (if played many times).
```

#### Variance

**Definition:** Variance measures **how spread out the values are** around the mean.

**Formula:**
```
Var(X) = E[(X - E[X])²]
       = E[X²] - (E[X])²
```

**Notation:** Var(X), σ², or V(X)

**Properties:**
- Var(X) ≥ 0 (always non-negative)
- Var(aX + b) = a² × Var(X)
- Larger variance = more spread out
- Smaller variance = values clustered near mean

**Standard Deviation:**
```
SD(X) = √Var(X) = σ

Easier to interpret (same units as X)
```

**Example:**
```
Dataset: {48, 49, 50, 51, 52}
Mean μ = 50

Deviations from mean: {-2, -1, 0, 1, 2}
Squared deviations: {4, 1, 0, 1, 4}

Variance = (4 + 1 + 0 + 1 + 4) / 5 = 2
Standard Deviation = √2 ≈ 1.414

Interpretation: Values deviate about 1.4 units from mean on average.
```

#### Application: Mean and Variance in Data Analysis

**Real Example - Test Scores:**

```
Class A: {60, 65, 70, 75, 80}
Mean = 70, Variance = 50, SD = 7.07

Class B: {40, 60, 70, 80, 100}
Mean = 70, Variance = 400, SD = 20

Both have same mean but different spreads!
Class B shows much more variation.
```

---

## Graph Theory Fundamentals

### What is a Graph?

A **graph** is a mathematical structure consisting of:
- **Nodes (Vertices):** Points or entities
- **Edges (Links/Arcs):** Connections between nodes

**Notation:** G = (V, E)
- V = set of vertices/nodes
- E = set of edges

**Visual Example:**
```
    A ---- B
   /|      |
  / |      |
 D  |      C
  \ |     /
   \|    /
    E---F

Nodes: {A, B, C, D, E, F}
Edges: {A-B, B-C, C-F, F-E, E-D, D-A, A-E}
```

### Key Graph Concepts

#### Adjacency

**Definition:** Two nodes are **adjacent** if there is an edge directly connecting them.

**Example:**
- A and B are adjacent (edge A-B exists)
- A and C are NOT adjacent (no direct edge)

**Adjacency Matrix:** A representation where entry [i,j] = 1 if nodes i and j are adjacent, 0 otherwise.

#### Degree

**Definition:** The **degree** of a node is the number of edges connected to it.

**For Undirected Graph:**
```
deg(A) = number of edges connected to A
```

**For Directed Graph:**
- In-degree: number of edges pointing TO the node
- Out-degree: number of edges pointing FROM the node

**Example:**
```
  A ---- B
 /|      |
D |      C
 \|     /
  E----F

deg(A) = 3 (connected to B, D, E)
deg(B) = 2 (connected to A, C)
deg(E) = 3 (connected to A, F, D)
```

#### Simple Graphs

**Definition:** A simple graph has:
- No loops (edge from node to itself)
- No multiple edges between same pair of nodes
- Undirected edges

**Example - NOT Simple:**
```
  A--A  (loop - not simple)
  |  |
  B--B  (multiple edges - not simple)
```

#### Directed Graphs

**Definition:** A directed graph has arrows on edges, indicating direction.

**Notation:** Edge A→B means direction from A to B.

**Example:**
```
    A ----→ B
    ↓       ↓
    D ←---- C

In-degree(A) = 0, Out-degree(A) = 2
In-degree(B) = 1, Out-degree(B) = 1
```

#### Complete Graphs

**Definition:** A complete graph has an edge between **every pair of nodes**.

**Notation:** Kₙ where n = number of nodes

**Example - K₄ (complete graph with 4 nodes):**
```
    A ---- B
   /|  \   |  \
  / | \  \ |  \
 D  |   \  \|  C
  \ |    \ |  /
   \|     \| /
```
Each node connects to every other node.

#### Bipartite Graphs

**Definition:** A graph whose nodes can be divided into two sets where **edges only go between sets**, never within a set.

**Visualization:**
```
Set 1: {A, B, C}
Set 2: {X, Y}

A --- X
B --- Y
C --- X
  \   /
    Y

No edges within Set 1 or Set 2.
```

**Complete Bipartite Graph Kₘ,ₙ:** Every node in Set 1 connects to every node in Set 2.

#### Paths and Cycles

**Path:** A sequence of nodes connected by edges, with no node repeated.

**Cycle:** A path that starts and ends at the same node.

**Example:**
```
Path: A → B → C → D
Cycle: A → B → C → A (returns to start)
```

#### Hamiltonian Cycle

**Definition:** A cycle that **visits every node exactly once** and returns to the starting node.

**Example - Traveling Salesman Problem:**
```
Cities: A, B, C, D, E
Route: A → B → C → D → E → A

This is a Hamiltonian cycle if:
- Every city visited exactly once
- Return to starting city
- This represents the optimal route.
```

**Applications:**
- Traveling salesman problem (route optimization)
- Circuit design
- Network routing

#### Graph Algorithms

**1. Breadth-First Search (BFS):**
- Explores nodes level by level
- Visits all neighbors at current depth before going deeper
- Good for finding shortest path

**2. Depth-First Search (DFS):**
- Explores as far as possible along each branch
- Backtracks when reaching dead end
- Good for topological ordering

**3. Dijkstra's Algorithm:**
- Finds shortest path from source to all vertices
- Uses weights on edges
- Greedy algorithm approach

**4. Kruskal's Algorithm:**
- Finds minimum spanning tree
- Selects edges in order of weight
- Ensures no cycles

---

### Applications of Graph Theory

1. **Computer Networks:** Modeling network topology, routing protocols
2. **Social Networks:** Representing relationships, analyzing influence
3. **Transportation:** Route planning, optimization of delivery networks
4. **Biology:** Protein interaction networks, genetic pathways
5. **Operations Research:** Scheduling, resource allocation
6. **Recommender Systems:** User-item connections

---

## Probabilistic Graphical Models

### What is a Probabilistic Graphical Model?

**Definition:** A probabilistic graphical model (PGM) is a **graphical representation of a probability distribution** over a set of random variables.

**Key Insight:** Marriage between **probability theory** and **graph theory**

### Why Probabilistic Graphical Models?

#### The Challenge

In complex systems with many variables, representing full joint probability distribution becomes intractable.

**Example - Medical Diagnosis:**
```
Variables: Flu, Hay Fever, Season, Congestion, Muscle Pain
(Binary variables, one with 4 values)

Full joint distribution space: 2 × 2 × 4 × 2 × 2 = 64 entries
With 100 variables: 2^100 entries (astronomically large!)

Problem: Cannot store, compute, or reason with such large distributions.
```

#### The Solution: PGMs

PGMs provide a **compact representation** by exploiting **conditional independence** structure in the domain.

**Key Idea:**
- Not every variable depends on every other variable
- We can "factor" the joint distribution into smaller pieces
- Each piece involves only a subset of variables
- This dramatically reduces parameters needed

**Example with PGM:**
Instead of storing 63 parameters for 64 values, we store only 17 parameters by factorizing!

### Core Concepts

#### Nodes and Edges

- **Nodes:** Represent random variables
- **Edges:** Represent probabilistic dependencies/interactions

#### Directed vs. Undirected

**Directed Graphical Models (Bayesian Networks):**
- Edges have arrows showing direction
- Represent **causal relationships**
- P(Effect | Cause)

**Undirected Graphical Models (Markov Networks):**
- Edges have no direction
- Represent **soft constraints** or **mutual influence**
- Not causal

### Representation, Inference, and Learning

**Three Key Tasks:**

1. **Representation:**
   - How to encode complex distributions compactly
   - Using graph structure to define factorization
   - Humans can understand the semantics

2. **Inference:**
   - Answering probabilistic queries
   - "What is P(X|Evidence)?"
   - Computing posterior probabilities

3. **Learning:**
   - Constructing models from data
   - Both structure and parameters
   - Data-driven approach

**Advantages of PGM Approach:**

1. **Tractable Representation:**
   - Even for high-dimensional distributions
   - Humans can understand and evaluate
   - Transparent semantics

2. **Efficient Inference:**
   - Algorithms work directly on graph structure
   - Exploiting conditional independence
   - Computationally feasible

3. **Data-Driven Learning:**
   - Learn from data instead of pure hand-crafting
   - Models reflect past experience
   - Can reveal surprising connections

---

### Factorization and Independence

#### Factorization

The graph structure defines how to **factor** (decompose) the joint distribution.

**For Directed Graph:**
```
p(x) = ∏ p(xₖ | pa(xₖ))

Product of conditional probabilities of each node given its parents.
```

**Example:**
```
Graph: Flu → Congestion ← Hayfever
       Flu → Muscle Pain

Factorization:
p(Flu, Hayfever, Congestion, Muscle_Pain)
= p(Flu) × p(Hayfever) × p(Congestion|Flu, Hayfever) × p(Muscle_Pain|Flu)
```

#### Conditional Independence

**Definition:** Two sets of variables A and B are conditionally independent given C if:
```
P(A, B | C) = P(A | C) × P(B | C)

Knowing C makes A and B independent.
```

**In Graphs:**
- For **directed graphs:** Use d-separation concept (more complex)
- For **undirected graphs:** Variables are conditionally independent if separated by conditioning set

**Practical Meaning:**
```
If you know whether it's rainy (C),
then knowing whether sprinkler is on (A)
tells you nothing more about wet grass (B) that rainfall already told you.

P(WetGrass, Sprinkler | Rainy) = P(WetGrass | Rainy) × P(Sprinkler | Rainy)
```

---

## Bayesian Networks

### Definition

A **Bayesian Network** is a **directed acyclic graph (DAG)** where:
- Nodes represent random variables
- Directed edges represent direct probabilistic dependencies
- Each node has a conditional probability table (CPT)

### Why "Acyclic"?

**Directed Acyclic Graph (DAG):**
- Has direction (arrows)
- No cycles (cannot follow arrows and return to starting node)
- Represents causal or temporal ordering

**Example - Valid Bayesian Network:**
```
    Weather
      ↓
    Sprinkler
    /    \
   ↓      ↓
Wet Grass Muddy_Shoes

No cycles - valid DAG
```

**Example - Invalid (has cycle):**
```
   A → B → C
   ↑       ↓
   +-------+

Following arrows: A → B → C → A (cycle - not allowed)
```

### Joint Probability Distribution

**Formula:**
```
For a Bayesian Network, the joint distribution factors as:

p(x) = ∏ p(xₖ | pa(xₖ))
       k=1 to n

where pa(xₖ) = parents of node xₖ
```

**Intuition:**
- Each variable depends only on its **immediate parents**
- Not on all other variables
- This is much more compact

### Conditional Probability Tables (CPTs)

**Definition:** For each node, specify the conditional probability of that node given all possible combinations of its parents' values.

**Example - Burglar Alarm:**
```
Burglary (B): {True, False}
Earthquake (E): {True, False}
Alarm (A): {True, False}

CPT for Alarm:
P(A | B, E):

B=T, E=T → P(A=T) = 0.95, P(A=F) = 0.05
B=T, E=F → P(A=T) = 0.94, P(A=F) = 0.06
B=F, E=T → P(A=T) = 0.29, P(A=F) = 0.71
B=F, E=F → P(A=T) = 0.001, P(A=F) = 0.999

(Both: 95% chance alarm triggers)
(Only Burglary: 94% chance)
(Only Earthquake: 29% chance)
(Neither: 0.1% chance)
```

### Real-World Example: Email Spam Filtering

**Problem:** Determine if an email is spam.

**Variables:**
- Spam (S): {True, False}
- Contains Offer (O): {True, False}
- Contains Links (L): {True, False}
- Known Sender (K): {True, False}

**Network Structure:**
```
     Spam
    /  |  \
   ↓   ↓   ↓
  O    L    K

Spam causes:
- Likely to have offers
- Likely to have suspicious links
- Unlikely to be from known sender
```

**CPTs:**
```
P(Spam) = {T: 0.1, F: 0.9}  (10% of emails are spam)

P(Offer | Spam):
  Spam=T → P(O=T) = 0.8    (80% of spam has offers)
  Spam=F → P(O=T) = 0.1    (10% of legitimate emails have offers)

P(Links | Spam):
  Spam=T → P(L=T) = 0.7    (70% of spam has links)
  Spam=F → P(L=T) = 0.2    (20% of legitimate emails have links)

P(Known | Spam):
  Spam=T → P(K=T) = 0.05   (5% from known senders)
  Spam=F → P(K=T) = 0.9    (90% from known senders)
```

**Query:**
```
P(Spam=T | Offer=T, Links=T, Known=F) = ?

Using Bayes rule and Bayesian Network structure,
we can compute probability email is spam given observations.
```

---

## Markov Networks (Undirected Graphical Models)

### Definition

A **Markov Network** (also called Markov Random Field) is an **undirected graphical model** where:
- Nodes represent random variables
- **Undirected edges** represent dependencies
- No assumed causality or direction
- Uses potential functions instead of CPTs

### Directed vs. Undirected

| Aspect | Bayesian Network | Markov Network |
|--------|-----------------|----------------|
| **Edges** | Directed (arrows) | Undirected (lines) |
| **Represents** | Causal relationships | Mutual influence/constraints |
| **CPT/Factors** | Conditional probabilities | Potential functions |
| **When to use** | Causal domains, diagnosis | Symmetric relationships, physics |

### Practical Example: Image Segmentation

**Problem:** Determine if each pixel is part of foreground or background.

**Variables:**
- Each pixel has a label: {Foreground, Background}
- Pixels influence neighboring pixels

**Network Structure:**
```
Undirected grid of pixels:

P11 -- P12 -- P13
|      |      |
P21 -- P22 -- P23
|      |      |
P31 -- P32 -- P33

Each pixel connected to neighbors (horizontal, vertical)
No direction - just mutual influence
```

**Modeling:**
```
Potential functions (not conditional probabilities):
- ψ(Pᵢⱼ): preference for specific labels (evidence from image)
- φ(Pᵢⱼ, Pᵢ₊₁ⱼ): encourages neighboring pixels to have same label
```

### Joint Distribution for Markov Networks

```
p(x) = (1/Z) ∏ φ(Dᵢ)

where:
- φ = potential functions (cliques of graph)
- Z = partition function (normalizing constant)
- Dᵢ = sets of variables in cliques
```

---

## Hidden Markov Models

### Definition

A **Hidden Markov Model (HMM)** is a probabilistic model where:
- Some variables are **hidden** (not directly observed)
- Some variables are **observed** (evidence)
- Hidden states determine the observed variables
- Time-dependent structure (sequence modeling)

### Model Components

**1. Hidden States:**
- Not directly observable
- Follow Markov property (next state depends only on current state)
- Sequence: S₁ → S₂ → S₃ → ...

**2. Observations:**
- Directly observable
- Depend on current hidden state
- Sequence: O₁, O₂, O₃, ...

**3. Transition Probabilities:**
- P(Sₜ₊₁ | Sₜ): Probability of next hidden state given current

**4. Emission Probabilities:**
- P(Oₜ | Sₜ): Probability of observing Oₜ given hidden state Sₜ

### Markov Property

**Definition:** The next state depends **only on the current state**, not on the history.

```
P(Sₜ₊₁ | S₁, S₂, ..., Sₜ) = P(Sₜ₊₁ | Sₜ)

Past states are irrelevant once we know current state.
```

### Real-World Example: Speech Recognition

**Problem:** Recognize spoken words from acoustic signals.

**Hidden States:** Phonemes (sounds)
- {/a/, /e/, /i/, /o/, /u/, ...}
- Speaker produces sequence of phonemes
- We cannot directly observe which phoneme is being produced

**Observations:** Acoustic Features
- Frequency spectrum of audio signal
- Loudness, pitch, etc.
- Directly measurable from microphone

**Process:**
```
Speaker: wants to say "hello"
Produces sequence: /h/ → /e/ → /l/ → /l/ → /o/

Hidden states:     h    →    e   →    l   →    l   →    o
(what we want)

Audio signal:      [features observed from microphone]
Observations:      o₁   →   o₂  →   o₃  →   o₄  →   o₅
(what we measure)

Task: Given observations o₁, o₂, ..., find most likely hidden states
```

**Transition Probabilities:**
```
P(/e/ | /h/) = 0.8   (after /h/, likely to hear /e/)
P(/a/ | /h/) = 0.1   (less likely /a/ after /h/)
P(/o/ | /h/) = 0.1
```

**Emission Probabilities:**
```
P(features₁ | /h/) = distribution of audio features for /h/ sound
P(features₂ | /e/) = distribution of audio features for /e/ sound
```

### Algorithms for HMMs

**1. Forward Algorithm:** Compute probability of observations

**2. Viterbi Algorithm:** Find most likely sequence of hidden states
- Given observations, find the sequence of hidden states that best explains them
- Used in speech recognition to find the spoken word

**3. Baum-Welch Algorithm:** Learn model parameters from data

---

## Why Probability in AI/ML

### The Core Challenge: Uncertainty

**Real-world problems are inherently uncertain:**
- Incomplete information (can't measure everything)
- Noisy data (measurements have errors)
- Stochastic processes (randomness is fundamental)
- Future events are unpredictable

**Example - Medical Diagnosis:**
```
Patient presents with fever and sore throat.
Possible causes:
- Strep throat (bacterial)
- Viral infection
- Common cold
- Allergies

Multiple plausible explanations - need probability to reason.
```

### How Probability Provides a Framework

**1. Modeling Uncertainty:**
- Use probability distributions to model what we don't know
- Assign degrees of belief to different hypotheses

**2. Prediction and Inference:**
- Given partial information, predict likely outcomes
- Compute posterior probabilities after observing evidence

**3. Learning from Data:**
- Update beliefs as we gather more information
- Improve models with more training data

**4. Decision Making:**
- Make optimal decisions despite uncertainty
- Minimize expected cost/loss

---

### Key Applications of Probability in AI

#### 1. Machine Learning Classification

**Problem:** Given features, predict class label

**Probabilistic Approach:**
```
P(Class | Features) = probability distribution over class labels
Model outputs: P(Cat|image) = 0.8, P(Dog|image) = 0.15, P(Bird|image) = 0.05

Decision: Choose class with highest probability
Confidence: Can quantify certainty of prediction
```

**Why Probability:**
- Confidence scores rather than just binary decisions
- Can reject uncertain predictions
- Natural way to handle classification uncertainty

#### 2. Natural Language Processing

**Problem:** Predict next word in sentence

**Example - Language Model:**
```
Given: "The cat sat on the ___"
Predictions:
P(word="mat" | context) = 0.6
P(word="chair" | context) = 0.3
P(word="table" | context) = 0.1

Generates coherent text by sampling from this distribution.
```

**Real Application - Text Generation:**
- GPT models use probability to generate next word
- Each output word is sampled from probability distribution
- Different samples → different outputs (creativity)

#### 3. Reinforcement Learning

**Problem:** Learn to maximize rewards through interaction

**Probabilistic Elements:**
- Stochastic environments (same action → different outcomes)
- Uncertain rewards
- Exploration: choosing uncertain actions to learn
- Policy: probability distribution over actions

**Example - AlphaGo:**
- Plays Go by learning value of board positions
- Uses probability to model uncertainty in future states
- Explores promising moves probabilistically
- Learns policy: P(best move) for each position

#### 4. Computer Vision

**Problem:** Segment image into regions, detect objects

**Probabilistic Approach:**
- Each pixel has probability of belonging to object/background
- Neighboring pixels influence each other (Markov Network)
- Combine visual evidence with prior beliefs
- Output: probability map

#### 5. Autonomous Systems

**Problem:** Make safe decisions despite uncertainty

**Example - Autonomous Driving:**
```
At intersection with traffic light malfunction:
- Probability car will run light: 0.3
- Probability pedestrian is present: 0.2
- Probability of collision given both: depends on timing/speed

Must use probability to estimate risk and decide action
(stop, proceed cautiously, or wait)
```

---

## Explainable AI (XAI)

### The Black Box Problem

**Traditional Deep Learning:**
- Neural networks learn non-interpretable features
- Weights and connections have no human meaning
- Can achieve high accuracy but no explanation for decisions

**Problem:**
```
Medical AI diagnoses disease with 95% accuracy.
Doctor asks: "Why did you predict cancer for this patient?"
AI: "I don't know - the network learned it from data."

This is unacceptable for critical decisions!
```

### What is Explainable AI?

**Definition:** Artificial intelligence where the results of the solution can be understood by humans.

**Key Requirement:**
- Not just accurate predictions
- But also **clear reasoning** for those predictions
- Humans can verify, validate, and trust the system

**Contrast:**
```
Black Box AI:
Input → [??? COMPLEX PROCESS ???] → Output

Explainable AI:
Input → [Transparent reasoning process] → Output + Explanation
```

### Role of Probabilistic Methods in XAI

#### How Probability Makes AI Explainable

**1. Probabilistic Reasoning:**
```
Instead of: "Model says patient has disease"
We can say: "Based on symptoms A, B, C:
- 70% chance of disease X
- 20% chance of disease Y
- 10% chance of disease Z

Given patient's risk factors, disease X is most likely.
Here's why [causal relationships]..."
```

**2. Causal Understanding:**
- Bayesian Networks explicitly show causal relationships
- Can ask "what if" questions
- Can understand effects of interventions

**3. Uncertainty Quantification:**
```
Instead of: "Prediction: 95% accurate"
We can say: "Prediction: Class A with 73% confidence"
- Confidence reflects actual uncertainty
- Can reject predictions with insufficient confidence
```

### Probabilistic Models for Explainability

**Advantages:**
- Transparent structure (graph shows relationships)
- Interpretable parameters (probabilities make sense)
- Can compute contributions of different evidence
- Can explain both positive and negative evidence

**Example - Disease Diagnosis with PGM:**
```
System predicts: P(Flu | fever, cough, no rash) = 0.85

Explanation:
"Based on observed symptoms:
- Fever contributes +0.50 (strong flu indicator)
- Cough contributes +0.25 (moderate flu indicator)
- Absence of rash contributes +0.10 (contradicts measles)
- Season (winter) contributes +0.05 (flu more common)
- Overall: 85% confidence in flu diagnosis"

Why not something else?
- Measles: ruled out by no rash (-0.60)
- COVID: less likely given symptom pattern (-0.15)
```

### Questions XAI Must Answer

1. **Why did you do that?**
   - What reasoning led to this decision?

2. **Why not something else?**
   - Why wasn't alternative chosen?

3. **When do you succeed/fail?**
   - What types of inputs work well/poorly?

4. **When can I trust you?**
   - How confident should I be?

5. **How do I correct an error?**
   - Can system learn from feedback?

**Probabilistic systems can answer all these!**

---

## Next Wave of AI - Probabilistic Computing

### From Three Waves of AI

**Wave 1: Logic/Rule-based (1950s-1980s)**
- Pre-programmed rules
- "If-then" logic
- Expert systems
- Problem: Cannot handle uncertainty, limited to known scenarios

**Wave 2: Statistical Learning (1990s-2010s)**
- Machine Learning learns patterns from data
- Neural Networks for perception
- Handles some uncertainty through learning
- Problem: Still struggles with reasoning under uncertainty

**Wave 3: Probabilistic AI (2020s onward)**
- Augment deep learning with probability
- Explicit reasoning about uncertainty
- Model both "what I know" and "what I don't know"
- Think through scenarios and consequences

### Example: Autonomous Driving

**Scenario:** Driving through intersection, see soccer ball roll into street

**Human Reasoning:**
- Based on experience, predict: "A child is likely running after the ball"
- Consider multiple scenarios: child from left, right, or already past
- Estimate probabilities for each scenario
- Decide action (stop) that's safest across scenarios
- All this happens in milliseconds

**Current AI Problems:**
- Traditional network doesn't model "child behind ball"
- No way to estimate probability of child
- Cannot reason through "what-if" scenarios
- Might not react appropriately

**Probabilistic AI Solution:**
```
P(Child present) = estimated from ball position, speed, street layout
P(Child from left) = 0.4
P(Child from right) = 0.3
P(Child already gone) = 0.3

Expected danger = weighted average over scenarios
Action: Stop (safest for all scenarios)
```

### Why Probabilistic Computing Matters

1. **Handle Noisy Data:**
   - Real-world data is messy
   - Need to reason despite imperfect information

2. **Make Better Decisions:**
   - Minimize expected loss/risk
   - Account for what could go wrong

3. **Improve Safety:**
   - Especially critical in autonomous systems
   - Can quantify and manage risk

4. **Enable Explainability:**
   - Humans understand probability
   - Can see reasoning process
   - Can verify decisions

### Current Evolution

**Intel's New Computing Architectures (2019+):**

1. **Quantum Computing:**
   - Solve certain problems exponentially faster
   - But still needs probabilistic interpretation
   - Error correction uses probability

2. **Neuromorphic Computing:**
   - Mimic biological neural networks
   - Use analog/digital circuits
   - Handles uncertainty more naturally

3. **Probabilistic Computing:**
   - Novel architectures for probability calculations
   - Efficient representation of uncertainty
   - Natural for Bayesian inference

---

## Summary and Key Takeaways

### Module 1 Overview

This module covered the **mathematical and conceptual foundations** for Probabilistic Graphical Models:

1. **Probability Fundamentals:**
   - Types of experiments
   - Probability definitions and interpretations
   - Axioms and rules

2. **Random Variables and Distributions:**
   - Discrete and continuous RVs
   - Common probability distributions
   - Mean and variance

3. **Graph Theory:**
   - Graph structures and terminology
   - Types of graphs and algorithms

4. **Probabilistic Graphical Models:**
   - Compact representation of distributions
   - Bayesian Networks (directed)
   - Markov Networks (undirected)
   - Hidden Markov Models (temporal)

5. **Applications in AI:**
   - Why probability matters
   - Machine learning applications
   - Explainable AI
   - Future probabilistic computing

### Key Concepts to Remember

- **PGMs encode complex probability distributions compactly**
- **Graphs represent conditional independence structure**
- **Three tasks: representation, inference, learning**
- **Bayesian Networks for causal reasoning**
- **Markov Networks for symmetric relationships**
- **HMMs for temporal/sequential data**
- **Probability enables uncertain reasoning in AI**

### Looking Ahead

In subsequent modules, you will:
- Learn inference algorithms (belief propagation, variational inference)
- Study learning algorithms (parameter estimation, structure learning)
- Apply PGMs to real-world problems
- Implement PGM-based AI systems

---

## Practice Problems with Solutions

### Problem 1: Classical Probability

**Question:** A bag contains 7 red balls, 12 blue balls, and 4 green balls. What is the probability of drawing a blue ball?

**Solution:**
```
Total balls = 7 + 12 + 4 = 23
Blue balls = 12
P(Blue) = 12/23 ≈ 0.522 or 52.2%
```

### Problem 2: Conditional Probability

**Question:** From the student survey table, what is P(Liberal | Female)?

**Solution:**
```
P(Liberal | Female) = P(Liberal ∩ Female) / P(Female)
                    = (30/137) / (77/137)
                    = 30/77
                    ≈ 0.390 or 39.0%
```

### Problem 3: Joint Probability

**Question:** From a deck of 52 cards, what is P(drawing Ace AND then drawing King without replacement)?

**Solution:**
```
First draw: Ace
P(1st Ace) = 4/52 = 1/13

After removing Ace:
Remaining: 51 cards, 4 Kings

Second draw: King (given 1st was Ace)
P(2nd King | 1st Ace) = 4/51

Joint probability:
P(1st Ace ∩ 2nd King) = (1/13) × (4/51) = 4/663 ≈ 0.0060 or 0.60%
```

### Problem 4: Independence

**Question:** Are "getting an A in course" and "being female" independent if:
- P(A) = 0.35
- P(Female) = 0.60
- P(A ∩ Female) = 0.15

**Solution:**
```
For independence: P(A) × P(Female) should equal P(A ∩ Female)

P(A) × P(Female) = 0.35 × 0.60 = 0.21
P(A ∩ Female) = 0.15

0.21 ≠ 0.15

Therefore, events are NOT independent.
Being female and getting A are dependent events.
(More likely or less likely to get A if female? Here, less likely.)
```

---

## References and Further Reading

1. **Probabilistic Graphical Models (Mumbai University)**
   - Techknowledge Publications
   - B.E. Computer Engineering Sem 5 Curriculum

2. **Graph Theory Fundamentals**
   - Graph algorithms and properties
   - Applications in computer science

3. **Bayesian Networks and Probabilistic Inference**
   - Standard references for PGM theory

4. **Hidden Markov Models**
   - Applications in speech recognition and signal processing

---

**End of Module 1 Comprehensive Notes**

---

*These notes provide a complete foundation for understanding Probabilistic Graphical Models. Each concept builds upon the previous ones, creating a cohesive framework for probability theory, graphs, and their integration in AI/ML systems.*
