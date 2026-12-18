# Deep Reinforcement Learning · in plain English

*The whole subject told as one continuous story, using one everyday example from the first page to the last. The goal is that you can explain this to someone over coffee, without notes, and have it make sense to them.*

There are no solved sums in this document. Textbooks and lecture notes already have those. This one holds the thing they assume you already have: the picture underneath.

> [!NOTE]
> **THE TECHNICAL NAME**
>
> Wherever a plain-English name differs from the standard technical term, a box like this one gives the technical wording. Use this document to understand the idea, and that wording when you read papers, textbooks or documentation.

### How to read this

- **Front to back, once, without stopping.** Do not look anything up, do not pause on a symbol you half-recognise. The first read is for the shape of the thing, not the detail.
- **Every idea arrives in the same four steps:** the question it answers, a picture, the idea in plain words, and only then the symbols. If a symbol appears before you have met it in words, that is a mistake on my side, not a gap on yours.
- **One example runs through all five chapters.** Nothing new is introduced without being shown on that same example first. Each chapter adds exactly one idea to the chapter before it.

### Contents

| | |
|---|---|
| [0 · The one big idea](#0--the-one-big-idea) | the sentence, the commute, the loop, the ladder |
| [1 · Learning by trying](#1--learning-by-trying) | state, action, reward, policy · return and γ · explore vs exploit · credit assignment |
| [2 · Many choices, one morning at a time](#2--many-choices-one-morning-at-a-time) | bandits · Q(a) · the update rule · ε-greedy, optimism, UCB · changing worlds |
| [3 · Where you are starts to matter](#3--where-you-are-starts-to-matter) | states · Markov property · MDP · v and q · Bellman equations |
| [4 · Working it out at the kitchen table](#4--working-it-out-at-the-kitchen-table) | dynamic programming · policy evaluation, improvement, iteration · value iteration |
| [5 · Learning it by driving it](#5--learning-it-by-driving-it) | Monte Carlo · first/every visit · exploring starts · off-policy |
| [6 · Connecting the dots](#6--connecting-the-dots) | the one thread · the comparison table · six sentences |

---

## 0 · The one big idea

Everything in this subject is one sentence, repeated at five levels of difficulty.

Here is the sentence.

> ### Learn what to do, by doing it badly first.

That is it. That is the entire subject. Nobody hands you the right answer. You act, the world responds, and you slowly work out which of your actions were responsible for the good things and which for the bad. Every piece of machinery in these five chapters exists to make that process faster or more reliable.

### The example we will use for everything

You drive to work every morning. There are a few possible routes. Traffic is different every day and you cannot see it in advance. Nobody ever tells you which route was the correct one — you only find out how long the drive you actually took ended up taking.

That is a reinforcement learning problem, exactly. And it is the only example in this document.

```mermaid
flowchart LR
    A["<b>YOU</b><br/>(the learner)"] -- "you choose a route" --> B["<b>THE WORLD</b><br/>(traffic, weather)"]
    B -- "it tells you where you are now,<br/>and how bad the drive was" --> A
    classDef you fill:#1f3a5f,stroke:#1f3a5f,color:#fff
    classDef world fill:#1b998b,stroke:#1b998b,color:#fff
    class A you
    class B world
```

*The loop you are in every single morning (repeat every morning, for months). This picture never changes for the rest of the subject — only what sits inside the two boxes gets richer.*

Look carefully at the bottom arrow. The world sends back two separate things, and keeping them apart is the single most useful habit you can build early:

- **Where you are now.** You took the left turn, so now you are on the highway at 8:05. That is a fact about your situation.
- **How bad that was.** It cost you twelve minutes. That is a judgement, a single number, and it is the only feedback you ever get.

> [!IMPORTANT]
> **IF THIS DIDN'T EXIST**
>
> If the world only told you where you were and never how good it was, you would be wandering with no opinion about anything — that is *unsupervised* learning. If it told you the correct route instead of a score, you would just copy it — that is *supervised* learning. Reinforcement learning is the awkward middle: a score, never an answer.

### The five chapters are one idea, climbed slowly

Students get lost here because the five chapters look like five topics. They are not. They are the same commute, with one thing added or removed each time.

```mermaid
flowchart TB
    S1["<b>1 · Learn by trying</b><br/>You are never told the right route. You find out by driving."]
    S2["<b>2 · + many choices</b><br/>Several routes. Which do you try, which do you trust?"]
    S3["<b>3 · + where you are</b><br/>Your position matters, and today's turn changes tomorrow."]
    S4["<b>4 · + you have the map</b><br/>Traffic odds known. Compute the answer, no driving."]
    S5["<b>5 · − the map again</b><br/>No odds. Drive it 500 times and average."]
    S1 --> S2 --> S3 --> S4 --> S5
    classDef c1 fill:#1f3a5f,stroke:#1f3a5f,color:#fff
    classDef c2 fill:#c77f0a,stroke:#c77f0a,color:#fff
    classDef c3 fill:#1b998b,stroke:#1b998b,color:#fff
    classDef c4 fill:#6b4bb5,stroke:#6b4bb5,color:#fff
    classDef c5 fill:#c0485d,stroke:#c0485d,color:#fff
    class S1 c1
    class S2 c2
    class S3 c3
    class S4 c4
    class S5 c5
```

*Each step is the one above it, plus exactly one new idea.*

Read that ladder again in a slightly different way, because this is the sentence that makes the whole subject hold together:

- **Chapter 2** is the commute with the map removed and the memory removed — you only pick a route, nothing carries over to tomorrow.
- **Chapter 3** gives you back the memory — where you are now affects what you can do next, and today's choice shapes tomorrow's options.
- **Chapter 4** hands you the map — if you knew the exact odds of traffic on every road, you could sit at your kitchen table and calculate the best route without ever driving.
- **Chapter 5** takes the map away again, which is the honest situation, and asks: can we still get the right answer just by driving it enough times? Yes. That is the whole chapter.

> [!TIP]
> **THE MOMENT IT CLICKS**
>
> Chapters 4 and 5 are the same question asked twice. Chapter 4 says "if I know how the world works, what should I do?" Chapter 5 says "I don't know how the world works, so I will find out by living in it." Nearly everything else in the subject is a compromise between those two.

---

## 1 · Learning by trying

*Chapter 1 — what makes this different from every other kind of learning you have studied.*

### 1.1 Why this is not ordinary machine learning

**THE QUESTION IT ANSWERS**

Every other model you have built was shown the right answer during training. Here, nobody ever shows you the right answer. So how can learning happen at all?

**THE PICTURE**

```mermaid
flowchart LR
    subgraph SUP["SUPERVISED"]
        direction TB
        S["Someone shows you<br/>1000 labelled photos.<br/><br/>You are told the<br/>right answer."]
    end
    subgraph UNS["UNSUPERVISED"]
        direction TB
        U["You get 1000 photos,<br/>no labels.<br/><br/>You find the groups<br/>yourself."]
    end
    subgraph REI["REINFORCEMENT"]
        direction TB
        R["You act, and only learn<br/>how good it was.<br/><br/>Nobody ever says<br/>what you should have done."]
    end
    SUP ~~~ UNS ~~~ REI
    classDef grey fill:#fff,stroke:#8995a6,color:#2b3138
    classDef teal fill:#edf7f5,stroke:#1b998b,stroke-width:3px,color:#2b3138
    class S,U grey
    class R teal
    style SUP fill:#e6e9ee,stroke:#8995a6
    style UNS fill:#e6e9ee,stroke:#8995a6
    style REI fill:#d3efeb,stroke:#1b998b
```

**THE IDEA, IN WORDS**

In supervised learning the teacher is generous: for every input it hands you the correct output, so learning is really just error correction. In reinforcement learning the teacher is stingy. It gives you one number per action and refuses to say what you should have done instead.

That stinginess is the whole difficulty, and it creates two problems that do not exist anywhere else in machine learning. First, to find out whether an untried route is good, you have to actually drive it and lose time. Second, when the number finally arrives, you have to work out which of your many earlier choices deserves the blame. Chapter 2 deals with the first problem and Chapters 3 to 5 deal with the second.

> [!IMPORTANT]
> **IF THIS DIDN'T EXIST**
>
> Without the stinginess there would be no subject. If someone could tell you the best route for every situation, you would store that list and be finished. Reinforcement learning exists precisely because that list does not exist and cannot be bought.

### 1.2 The four words you will meet on every page from here

**THE QUESTION IT ANSWERS**

Any reinforcement learning problem has to be described before it can be solved. What is the smallest set of words that describes all of them?

**THE PICTURE**

```mermaid
flowchart TB
    A1["<b>STATE</b><br/>where you are"] --> A2["At the junction,<br/>8:05 am, raining"]
    B1["<b>ACTION</b><br/>what you do"] --> B2["Turn left onto<br/>the highway"]
    C1["<b>REWARD</b><br/>how it went"] --> C2["-12 minutes<br/>(you want this high)"]
    D1["<b>POLICY</b><br/>your habit"] --> D2["&quot;If raining,<br/>take the highway&quot;"]
    classDef state fill:#1f3a5f,stroke:#1f3a5f,color:#fff
    classDef action fill:#c77f0a,stroke:#c77f0a,color:#fff
    classDef reward fill:#1b998b,stroke:#1b998b,color:#fff
    classDef policy fill:#6b4bb5,stroke:#6b4bb5,color:#fff
    classDef ex fill:#f1f4f9,stroke:#c8d0dc,color:#2b3138
    class A1 state
    class B1 action
    class C1 reward
    class D1 policy
    class A2,B2,C2,D2 ex
```

*The same four words describe every problem in this subject.*

**THE IDEA, IN WORDS**

Four words carry the entire subject. **State** is everything about your situation that matters right now. **Action** is a choice available to you in that situation. **Reward** is the single number the world returns, and it is always a number you want to be large. **Policy** is your rule for choosing — not a single decision, but your standing habit, the thing that answers "what do I do when I find myself here?"

The point of the whole subject is to improve one of those four things: the policy. State, action and reward are given to you by the problem. The policy is yours, it is the only thing you control, and every algorithm you will learn is a different way of making it better.

> [!WARNING]
> **EASY TO MIX UP**
>
> Notice that reward is a number you want to be high, but a drive you want to be short. So the reward for a twelve-minute drive is written as minus twelve, not twelve. This flip catches people constantly. The rule is simple: if the thing is bad, the reward is negative.

> [!NOTE]
> **THE TECHNICAL NAME**
>
> your standing habit → **policy**, written π. where you are → **state**, *s*. what you do → **action**, *a*. how it went → **reward**, *r*. A policy π(a|s) simply reads "how likely I am to do *a*, when I am in *s*".

### 1.3 Reward and value are not the same thing

**THE QUESTION IT ANSWERS**

Turning onto a fast slip road feels great for two minutes and then dumps you into a jam. How do you tell apart an action that feels good now from an action that is actually good?

**THE IDEA, IN WORDS**

Reward is immediate pleasure or pain. It is what you get right now, this minute. Value is the total of everything you expect to get from here onward, if you carry on the way you normally do.

The slip road has high reward and low value. A slow crawl through a side street that lets you skip the motorway entirely has low reward and high value. Almost every mistake a learning agent makes is confusing those two, and almost every algorithm in this subject is a method for estimating value when all you can actually observe is reward.

Adding up the future is easy to write down. Call this morning's drive a sequence of small rewards, one after another, and the total is called the **return**:

**NOW THE SYMBOLS**

```text
G = r₁ + r₂ + r₃ + …
```

There is one wrinkle. If the journey never ends, that sum never ends either, and you cannot compare two infinite numbers. So each step into the future is shrunk slightly before it is added in:

```text
G = r₁ + γ·r₂ + γ²·r₃ + …
```

| Symbol | Meaning |
|---|---|
| **G** | The return. Everything you get from now until the end, added up. Not a single reward — the whole rest of the trip. |
| **r₁, r₂, …** | The rewards, in the order they arrive. The first one is the next thing that happens to you. |
| **γ** (gamma) | How much you care about tomorrow. A number between 0 and 1. At γ = 0 you are completely impulsive: only the next minute exists. At γ close to 1 you are patient: a delay an hour from now matters almost as much as one right now. Nothing more mysterious than that. |

> [!TIP]
> **THE MOMENT IT CLICKS**
>
> γ is not a mathematical trick to make sums converge, even though it does that too. It is a personality setting. Turn it down and your agent becomes short-sighted and greedy; turn it up and it becomes willing to suffer now for a better finish. When you see γ = 0.9 in a paper or textbook, read it as "fairly patient".

> [!NOTE]
> **THE TECHNICAL NAME**
>
> the total of everything from here on → **return**, *G*. what you expect that total to be, starting from state *s* → the **value** of *s*, *v(s)*. γ → the **discount factor**.

### 1.4 The tension that never goes away

**THE QUESTION IT ANSWERS**

You have driven the same route for three weeks and it averages 35 minutes. Should you try the unknown road tomorrow, or not?

**THE PICTURE**

```mermaid
flowchart LR
    E["<b>EXPLOIT</b><br/><br/>Take the route that has been best so far.<br/><br/>Safe. But if a better route exists,<br/>you will never find it."]
    X["<b>EXPLORE</b><br/><br/>Try something else today.<br/><br/>Might cost you 20 minutes.<br/>Might save you 20 every day after."]
    E -. "vs" .- X
    classDef exploit fill:#edf7f5,stroke:#1b998b,stroke-width:3px,color:#2b3138
    classDef explore fill:#faf6ea,stroke:#c77f0a,stroke-width:3px,color:#2b3138
    class E exploit
    class X explore
```

**THE IDEA, IN WORDS**

There is no clean answer, and that is the point. Every morning you must spend your one drive on either confirming what you already believe or on finding out something new, and you cannot do both with one drive. Spend every morning exploiting and you will never discover the better road. Spend every morning exploring and you will have excellent knowledge and a terrible average commute.

This is called the **exploration–exploitation trade-off**, and it is the only problem in the subject that is genuinely unsolvable. You cannot remove it. You can only manage it, and the sensible way to manage it is to explore a lot early, when your beliefs are worthless, and taper off later, when they are worth something. Chapter 2 is almost entirely about doing that tapering well.

> [!IMPORTANT]
> **IF THIS DIDN'T EXIST**
>
> Nothing forces an agent to explore. An agent that only ever exploits will lock onto the first route that happened to go well on day one and defend that choice forever, with complete confidence and no evidence. That failure is common enough to have a name: it is stuck in a **local optimum**.

### 1.5 The reason this is hard: the blame arrives late

**THE QUESTION IT ANSWERS**

You arrive twenty-five minutes late. Which of the forty decisions you made that morning was the bad one?

**THE PICTURE**

```mermaid
flowchart LR
    T0(("0")) --> T1(("0")) --> T2(("0")) --> T3(("0")) --> T4(("-25"))
    T0 ~~~ L0["8:00<br/>leave"]
    T1 ~~~ L1["8:05<br/>turn left"]
    T2 ~~~ L2["8:15<br/>stuck"]
    T3 ~~~ L3["8:40<br/>still stuck"]
    T4 ~~~ L4["8:55<br/>arrive late"]
    T4 -. "blame has to travel back" .-> T0
    classDef ok fill:#1f3a5f,stroke:#1f3a5f,color:#fff
    classDef bad fill:#c0485d,stroke:#c0485d,color:#fff
    classDef lbl fill:none,stroke:none,color:#2b3138
    class T0,T1,T2,T3 ok
    class T4 bad
    class L0,L1,L2,L3,L4 lbl
    linkStyle 9 stroke:#c77f0a,stroke-width:3px,color:#c77f0a
```

*The bad news arrives at 8:55. The mistake was made at 8:05. That gap is the whole difficulty.*

**THE IDEA, IN WORDS**

The turn at 8:05 looked completely harmless. Nothing bad happened for ten minutes. The punishment landed at 8:55, by which time you had made thirty more choices, most of them fine. Working out that the 8:05 turn was the culprit — and that the choices after it were blameless — is called the **credit assignment problem**.

Hold on to this, because it explains the shape of the rest of the subject. Value functions exist to solve it: if you can estimate the value of being on the highway at 8:05, you no longer have to wait until 8:55 to know the turn was bad. You can judge the decision at the moment you make it. That is why so much effort goes into estimating value rather than simply collecting rewards.

### 1.6 Two ways to learn, and the rest of the subject

**THE QUESTION IT ANSWERS**

Do you work it out in your head before driving, or do you just drive and see?

**THE IDEA, IN WORDS**

If you happen to possess a perfect traffic model — the probability of congestion on every road at every hour — then you never need to drive at all. You can sit at the kitchen table and reason your way to the best policy. That is **model-based** learning, and it is Chapter 4.

If you have no such model, which is the normal human situation, you have exactly one source of truth: actually driving, many times, and averaging what happened. That is **model-free** learning, and it is Chapter 5.

| | You have the map (Chapter 4) | You do not (Chapter 5) |
|---|---|---|
| **What you need** | The odds of every outcome, known in advance | Nothing but the ability to try it |
| **How you learn** | Calculate, on paper, before acting | Drive it many times, average the results |
| **Cost** | Cheap to run, but the map rarely exists | No map needed, but you pay in time and bad drives |
| **Honest verdict** | Beautiful and usually unavailable | Ugly and usually what you actually use |

> [!TIP]
> **THE MOMENT IT CLICKS**
>
> When someone says a method is "model-free", they are not saying it has no model of anything. They are saying it never needed to be told the rules of the world in advance. It learned them by living in it. Most of modern reinforcement learning is model-free for exactly that reason.

### Where you are now

If Part 1 has worked, you should be able to say the following out loud without looking: the agent acts, the world replies with a situation and a score, the score is stingy and late, value is the sum of future scores and matters more than any single one, and the agent's job is to improve its standing habit for choosing. Everything from here is detail hung on that frame.

> [!TIP]
> **THE MOMENT IT CLICKS**
>
> Part 2 adds exactly one thing to this picture: several choices and a limited number of mornings. It strips out the state entirely — no "where you are", no tomorrow — so that the exploration question from 1.4 can be studied on its own, with nothing else in the way. That stripped-down problem is called a **bandit**.

---

## 2 · Many choices, one morning at a time

*Chapter 2 — the commute with everything removed except the choice itself.*

### 2.1 Why we throw most of the problem away

**THE QUESTION IT ANSWERS**

The exploration question from 1.4 is genuinely hard. Can we study it on its own, before piling anything else on top?

**THE PICTURE**

```mermaid
flowchart LR
    subgraph REAL["THE REAL COMMUTE"]
        direction TB
        R1["where you are"] ~~~ R2["which route you pick"] ~~~ R3["how long it took"] ~~~ R4["where that leaves you"]
    end
    subgraph BAND["THE BANDIT VERSION"]
        direction TB
        B1["✗ where you are (removed)"] ~~~ B2["which route you pick"] ~~~ B3["how long it took"] ~~~ B4["✗ where that leaves you (removed)"]
    end
    REAL ~~~ BAND
    classDef navy fill:#fff,stroke:#fff,color:#1f3a5f
    classDef amber fill:#fff,stroke:#fff,color:#c77f0a
    classDef teal fill:#fff,stroke:#fff,color:#1b998b
    classDef gone fill:#fff,stroke:#fff,color:#a9b4c2,stroke-dasharray:4 3
    classDef keep fill:#fff,stroke:#fff,color:#1f3a5f
    class R1,R4 navy
    class R2 amber
    class R3 teal
    class B1,B4 gone
    class B2,B3 keep
    style REAL fill:#fff,stroke:#c8d0dc
    style BAND fill:#edf7f5,stroke:#1b998b,stroke-width:3px
```

*Two things left. That is the point.*

**THE IDEA, IN WORDS**

Chapter 2 does something that looks like cheating and is actually good sense. It deletes the state. There is no "where you are" any more, and no tomorrow. Every morning is identical and completely independent of the last one. You wake up, you pick one of four routes, you get told how long it took, and the day resets.

What survives is exactly two things: a set of choices, and a number after each choice. Nothing you do today changes anything about tomorrow. That is deliberately unrealistic, and it is what makes the chapter useful — with everything else stripped out, the only question left on the table is the one we actually want to study: which route do I try next, and why?

> [!NOTE]
> **THE TECHNICAL NAME**
>
> this stripped-down problem → the **k-armed bandit**. The name comes from slot machines, each with its own lever and its own unknown payout. Four routes, four levers, same thing.

> [!IMPORTANT]
> **IF THIS DIDN'T EXIST**
>
> Without this simplification you would be trying to learn which actions are good at the same time as learning how the world moves between states. Two unknowns at once. Chapter 2 holds one of them still so you can see the other clearly.

### 2.2 What you believe about each route

**THE QUESTION IT ANSWERS**

You have driven the highway eleven times. How do you turn eleven messy drives into one number you can actually compare against the other routes?

**THE IDEA, IN WORDS**

You average them. If the highway took 30, 36, 28, 41 and so on, your belief about the highway is simply the mean of everything you have seen. That number is called the **action value**, and it is your current best guess at what that route is worth.

Two words matter enormously here and students routinely blur them. The **true value** of the highway is a real fact about the world: the long-run average time it would take if you drove it forever. You never know it. Your **estimate** is what you have worked out from the handful of drives you actually made. The whole chapter is about dragging your estimate closer to the truth, while not losing too much time in the process.

**NOW THE SYMBOLS**

```text
Q(a) = average of all the times you got when you chose a
```

| Symbol | Meaning |
|---|---|
| **a** | An action — here, one of the routes. |
| **Q(a)** | Your current estimate of how good action *a* is. Not the truth. Just your best guess from the evidence so far. |
| **q\*(a)** | The true value of *a*, which exists but which you will never be handed. The little star always means "the real thing, not my guess". |

> [!WARNING]
> **EASY TO MIX UP**
>
> The star in q\*(a) does not mean "best action". It means "true value". The best action is the one whose true value is highest. Same star, different job — watch for it in Chapters 3 and 4 too, where v\* and π\* appear.

### 2.3 The one update rule behind the whole subject

**THE QUESTION IT ANSWERS**

Re-averaging eleven numbers every morning is wasteful, and in a real system you cannot store every drive you ever made. Can you keep the average up to date without keeping the history?

**THE PICTURE**

```mermaid
flowchart LR
    N["<b>NEW<br/>belief</b>"] ~~~ EQ["="] ~~~ O["<b>OLD<br/>belief</b>"] ~~~ PL["+"] ~~~ ST["<b>STEP<br/>size</b><br/><i>how much you move</i>"] ~~~ TM["×"] ~~~ SU["<b>SURPRISE</b><br/><i>what happened − what you expected</i>"]
    classDef navy fill:#1f3a5f,stroke:#1f3a5f,color:#fff
    classDef amber fill:#c77f0a,stroke:#c77f0a,color:#fff
    classDef red fill:#c0485d,stroke:#c0485d,color:#fff
    classDef op fill:none,stroke:none,color:#5b6573,font-size:28px
    class N,O navy
    class ST amber
    class SU red
    class EQ,PL,TM op
```

*This one line is the shape of almost every update in the entire subject.*

**THE IDEA, IN WORDS**

Yes, and the way you do it turns out to be the single most important pattern in the subject. You keep only your current belief. When a new drive comes in, you compare what happened against what you expected, and you nudge your belief a little way in the direction of the difference.

Say you expected 32 minutes and the drive took 38. You were six minutes wrong, and wrong in the optimistic direction. So you move your belief up — not all the way to 38, because one drive is not the truth, but partway. How far you move is the **step size**.

**NOW THE SYMBOLS**

```text
Q_new = Q_old + α · ( reward − Q_old )
```

| Symbol | Meaning |
|---|---|
| **Q_old** | What you believed before this morning. |
| **reward** | What actually happened this morning. |
| **reward − Q_old** | The surprise. How wrong you were, and in which direction. If it is zero, nothing changes — you had already predicted it. |
| **α** (alpha) | The step size: how seriously you take one morning's news. Small α means a cautious learner who needs lots of evidence. Large α means a jumpy one that believes the most recent thing it saw. |

> [!TIP]
> **THE MOMENT IT CLICKS**
>
> Burn this shape into your memory, because it comes back in every single remaining chapter with different words on it: **new guess = old guess + step × surprise**. When you meet a long update equation later and it looks unfamiliar, look for that shape inside it. It is nearly always there.

> [!NOTE]
> **THE TECHNICAL NAME**
>
> the surprise → the **error term**. α → the **step-size parameter**, also called the **learning rate**. Setting α = 1/n, where n is the number of times you have tried that action, recovers the plain average exactly.

### 2.4 Deciding what to drive tomorrow

**THE QUESTION IT ANSWERS**

You now have a number for each route. What do you actually do with them?

**THE IDEA, IN WORDS**

The obvious answer is to take the best one. Always drive whichever route currently has the best estimate. This is called acting **greedily**, and it fails in a way that is worth understanding properly, because it fails quietly.

Suppose on day one the river road happened to be clear and took 24 minutes, while the highway hit roadworks and took 44. A greedy driver now believes the river road is best and will drive it every single day for the rest of their life. The highway never gets a second chance to prove itself. The belief is never contradicted, because it is never tested. The driver feels entirely confident and is entirely wrong.

The standard fix is almost embarrassingly simple. Most mornings, take the best route. But occasionally — say one morning in ten — ignore your beliefs completely and pick a route at random. That small, stubborn dose of randomness is enough to make sure every route keeps being sampled, so a wrong belief eventually gets corrected.

**THE PICTURE**

![Chance of trying something new over 120 mornings: a sensible schedule that starts near 0.9 and decays toward ~0.03; a fixed epsilon of 0.1 as a flat dashed line; and pure greedy as a flat dotted line at 0.](images/exploration-schedules.png)

*Three ways to spend your mornings. The teal line is what you want: heavy exploring while your beliefs are worthless, then settling down once they are worth something.*

| Term | Meaning |
|---|---|
| **ε** (epsilon) | How often you ignore your own advice. ε = 0.1 means one morning in ten is spent trying something at random, whether or not you think it is a good idea. |
| **greedy** | Always take the current best. ε = 0. |
| **ε-greedy** | Take the current best, except ε of the time, when you pick at random. |

> [!WARNING]
> **EASY TO MIX UP**
>
> On the random mornings, the choice is from *all* the routes, including the one you already think is best. It is not "best, or one of the others". That detail changes the arithmetic when you work out how often each route gets driven.

### 2.5 Two better ways to explore

**THE QUESTION IT ANSWERS**

Random exploring is blind. It wastes mornings on routes you already know are terrible. Can you explore more cleverly than by coin flip?

**THE IDEA, IN WORDS**

There are two neat tricks, and both are worth knowing because they come from completely different instincts.

The first is **optimism**. Before you have driven anything, set all your beliefs absurdly high — assume every route is wonderful. Then just act greedily, with no randomness at all. What happens is rather elegant: you take the best-looking route, reality disappoints you, that route's estimate drops, and now a different untried route looks best. You end up trying everything, not because you were told to explore, but because disappointment keeps pushing you onto fresh ground. Once every route has been tried a few times the optimism has worn off and you settle down naturally.

The second is to **explore where you are uncertain**, which is much closer to how a careful person actually thinks. A route you have driven sixty times needs no further investigation, whatever its average. A route you have driven twice could be anything. So instead of judging a route on its estimate alone, judge it on the best it could plausibly be, given how little you know about it.

**THE PICTURE**

![Plausible range of drive time (minutes, shorter is better) for four routes. Highway: about 32 min, range roughly 30.5–33.5, driven 40 times. Back lanes: about 34 min, range roughly 32–36, driven 25 times. Ring road: about 33 min, range roughly 24–42, driven only 2 times, annotated "could be this good and you don't know". River road: about 36 min, range roughly 34.8–37.3, driven 60 times.](images/ucb-uncertainty.png)

*Each bar is how uncertain you are. The ring road has a mediocre average but a huge range — and the optimistic end of that range beats everything else, so it is worth a morning.*

> [!NOTE]
> **THE TECHNICAL NAME**
>
> optimistic starting beliefs → **optimistic initial values**. judging a route by the best it could plausibly be → **UCB**, upper confidence bound. The UCB formula adds a bonus term to Q(a) that grows when an action has been tried rarely and shrinks as you try it more.

> [!TIP]
> **THE MOMENT IT CLICKS**
>
> The difference in one line: ε-greedy explores at random, optimism explores because it is disappointed, and UCB explores where it is ignorant. Only the last one is actually paying attention to what it does not know.

### 2.6 When the world will not sit still

**THE QUESTION IT ANSWERS**

A new bypass opens. The highway that was best for two years is now second best. Will your learner notice?

**THE IDEA, IN WORDS**

If you have been taking a plain average of every drive ever, then no, not for a very long time. After six hundred drives, one new piece of evidence moves your average by roughly one part in six hundred. Your learner has become so confident that it has effectively stopped learning. Old news from two years ago is still outvoting what happened this morning.

The fix is to stop averaging everything equally and start forgetting. Keep the step size **fixed** rather than letting it shrink as evidence accumulates. With a fixed step size, every new morning moves your belief by the same fraction regardless of how much history you have, which means old evidence quietly fades out of the estimate instead of accumulating forever. You trade a little stability for the ability to keep up.

| | Step size shrinks (1/n) | Step size stays fixed (α) |
|---|---|---|
| **What it does** | Averages everything you have ever seen, equally | Weights recent drives more, old ones fade away |
| **Good when** | The world is stable and never changes | The world drifts — roadworks, new bypasses, seasons |
| **Weakness** | Eventually stops reacting to anything | Never fully settles; always a bit jumpy |

> [!NOTE]
> **THE TECHNICAL NAME**
>
> a world that keeps changing → a **nonstationary** problem. Fixed α gives an **exponentially weighted average**: every past reward still counts, but its weight decays the further back it is.

### Where you are now

Chapter 2 gave you three things you will use for the rest of the subject: a way to hold a belief about how good something is, a way to update that belief cheaply from one new experience, and an honest treatment of the fact that you have to spend real mornings to find anything out.

> [!TIP]
> **THE MOMENT IT CLICKS**
>
> Part 3 gives back the thing Chapter 2 deleted: where you are. The moment your position matters, today's choice starts shaping tomorrow's options, and a single number per action is no longer enough to describe the problem. Everything gets harder, and considerably more interesting.

---

## 3 · Where you are starts to matter

*Chapter 3 — the commute with its memory given back. The framework the rest of the subject is built on.*

### 3.1 The moment bandits stop being enough

**THE QUESTION IT ANSWERS**

Chapter 2 treated every morning as independent. Is that ever true of an actual journey?

**THE PICTURE**

```mermaid
flowchart LR
    H["<b>Home</b><br/>8:00"]
    HW["<b>Highway</b><br/>8:05"]
    SS["<b>Side street</b><br/>8:05"]
    TG["<b>Toll gate</b><br/>only option"]
    TW["<b>Two ways in</b><br/>choice remains"]
    H --> HW --> TG
    H --> SS --> TW
    classDef home fill:#1f3a5f,stroke:#1f3a5f,color:#fff
    classDef amber fill:#c77f0a,stroke:#c77f0a,color:#fff
    classDef teal fill:#1b998b,stroke:#1b998b,color:#fff
    class H home
    class HW,TG amber
    class SS,TW teal
    linkStyle 0,1 stroke:#c77f0a,stroke-width:3px
    linkStyle 2,3 stroke:#1b998b,stroke-width:3px
```

*One choice at 8:05 decides what choices you even have at 8:20.*

**THE IDEA, IN WORDS**

No, and the picture shows why. The turn you take at 8:05 does not merely cost you a few minutes. It decides which junctions you reach at all. Commit to the highway and you are locked into the toll gate whether you like it or not. Take the side street and you still have options later.

This breaks the bandit model completely. In Chapter 2 a route was worth a single number, because nothing carried over. Now the same action can be excellent or disastrous depending on where you are when you take it, and — harder still — part of an action's worth is not the time it costs but the position it leaves you in.

> [!IMPORTANT]
> **IF THIS DIDN'T EXIST**
>
> Without states you cannot express the most ordinary fact about travelling: that a slow move into a good position can beat a fast move into a dead end. Chess players, negotiators and anyone who has taken a deliberately long way round already know this. Chapter 3 is simply the machinery for saying it precisely.

### 3.2 How much of the past do you have to carry?

**THE QUESTION IT ANSWERS**

To decide what to do next, do you need to remember the entire morning, or just where you are standing?

**THE PICTURE**

```mermaid
flowchart LR
    P["<b>THE WHOLE STORY SO FAR</b><br/><br/>left at 8:00 · took the bypass · stopped for fuel<br/>· missed the turn · doubled back · now on the ring road"]
    Q["<b>ALL YOU NEED</b><br/><br/><b>on the ring road,<br/>8:32</b>"]
    P --> Q
    classDef past fill:#f5eff1,stroke:#dcb8c2,stroke-width:2px,color:#5c4048
    classDef now fill:#edf7f5,stroke:#1b998b,stroke-width:3px,color:#1f3a5f
    class P past
    class Q now
```

*If where you are now tells you everything the past would have told you, you can throw the past away. That is the Markov property.*

**THE IDEA, IN WORDS**

Here is a very useful assumption, and the whole subject leans on it. If knowing where you are right now tells you everything that the full history would have told you, then you can throw the history away and keep only the present.

On the ring road at 8:32, it does not matter how you came to be there — whether you took a wrong turn or sailed through. What happens next depends on the ring road at 8:32. That is all. When a problem has this property, decision-making becomes finite instead of infinite: you need a rule for each situation, not a rule for each possible life story.

Notice this is a statement about what you chose to put in the state, not a law of nature. If you defined the state as only "on the ring road" and forgot the time, it would be false — the ring road at 8:32 and at 11:00 behave quite differently. Building a good state description is exactly the work of making this assumption true.

> [!NOTE]
> **THE TECHNICAL NAME**
>
> "the present is enough" → the **Markov property**. A problem with states, actions, rewards and this property is a **Markov Decision Process**, an **MDP**. Nearly everything from here to the end of the subject assumes you are in one.

### 3.3 The four things that define a problem

**THE QUESTION IT ANSWERS**

Somebody hands you a new problem. What is the minimum you must be told before you can even begin?

**THE IDEA, IN WORDS**

Four things, and a fifth that describes you rather than the problem.

| Piece | In the commute | Plain meaning |
|---|---|---|
| **States** | Every junction, with the time of day | All the situations you could find yourself in |
| **Actions** | Which way to turn at each junction | What you are allowed to do in each situation |
| **Transitions** | Highway at 8:05 → jammed 40% of the time | How the world moves you on, including its randomness |
| **Rewards** | Minus the minutes each leg costs you | The number the world returns after each move |
| **Discount γ** | How patient a driver you are | Yours, not the problem's. How much the future counts |

The third row is the one that deserves attention, because it is where the difficulty lives. The world is not obliged to do what you intended. You turn onto the highway meaning to go fast; forty per cent of the time there is a jam and you go slowly. Your action does not determine the outcome, it only shifts the odds. Every hard thing in this subject traces back to that single fact.

> [!NOTE]
> **THE TECHNICAL NAME**
>
> transitions → **p(s′, r | s, a)**, read as "the chance of landing in s′ and collecting r, given that I did a in s". The prime mark on s′ always means "the next one", never a derivative.

> [!WARNING]
> **EASY TO MIX UP**
>
> Rewards belong to the world, not to you. You do not get to award yourself a point for a clever move. If the problem says a leg costs twelve minutes, that is the reward, however brilliant your reasoning was. The only thing you control is which action you take.

### 3.4 Value of a place, value of a move

**THE QUESTION IT ANSWERS**

In Chapter 2 one number per route was enough. What do you need now?

**THE PICTURE**

```mermaid
flowchart LR
    V["<b>v(s) — value of a PLACE</b><br/><br/>&quot;How good is it to be here,<br/>if I carry on as usual?&quot;<br/><br/>Tells you where you want to be.<br/>Does not tell you how to get there."]
    Qn["<b>q(s,a) — value of a MOVE</b><br/><br/>&quot;How good is it to do this,<br/>from here?&quot;<br/><br/>Compare the moves, pick the best.<br/>This is the one you can act on."]
    V ~~~ Qn
    classDef place fill:#f1f4f9,stroke:#1f3a5f,stroke-width:3px,color:#2b3138
    classDef move fill:#edf7f5,stroke:#1b998b,stroke-width:3px,color:#2b3138
    class V place
    class Qn move
```

**THE IDEA, IN WORDS**

You need two kinds of number, and understanding why is worth more than memorising either.

The first asks: *how good is it to be here?* Standing at a particular junction at a particular time, assuming you carry on driving the way you normally drive, how much total time are you looking at? That is the **value of a place**. It is a judgement about a situation.

The second asks: *how good is it to do this, from here?* Specifically taking the highway, right now, and then carrying on as usual afterwards. That is the **value of a move**.

Here is why the second one matters more in practice. Knowing that the toll gate is a bad place to be does not tell you how to avoid it. But if you have a number for every move available to you right now, you can simply compare them and take the best. The value of a place tells you where you would rather be; the value of a move tells you what to do about it. That distinction comes back with real force in Chapter 5, where losing the map makes place-values almost useless on their own.

**NOW THE SYMBOLS**

| Symbol | Meaning |
|---|---|
| **vπ(s)** | **Value of a place.** Starting in state *s* and following your usual habit π, how much total future reward do you expect? The little π on top is the reminder that this number is only true for the way you currently drive. |
| **qπ(s,a)** | **Value of a move.** Do *a* now even if it is not your habit, then go back to following π. Lets you compare alternatives from the same spot. |
| **v\*(s), q\*(s,a)** | The same two numbers, but assuming you drive **as well as it is possible to drive**. The star means optimal — these are the targets everything is reaching for. |

### 3.5 The equation the whole subject turns on

**THE QUESTION IT ANSWERS**

Working out the value of a place means adding up an entire uncertain future. That sounds impossible. Is there a shortcut?

**THE PICTURE**

```mermaid
flowchart TB
    ROOT(("&nbsp;")) --- RL["where you are now"]
    ROOT --> HWY(("&nbsp;"))
    ROOT --> LNS(("&nbsp;"))
    HWY --> L1(("&nbsp;"))
    HWY --> L2(("&nbsp;"))
    LNS --> L3(("&nbsp;"))
    LNS --> L4(("&nbsp;"))
    HWY --- HL["take the highway"]
    LNS --- LL["take the lanes"]
    L2 --- BL["where you could end up, and what each of those places is worth"]
    L3 --- BL
    classDef root fill:#1f3a5f,stroke:#1f3a5f,color:#fff
    classDef mv fill:#c77f0a,stroke:#c77f0a,color:#fff
    classDef leaf fill:#1b998b,stroke:#1b998b,color:#fff
    classDef lbl fill:none,stroke:none,color:#2b3138
    class ROOT root
    class HWY,LNS mv
    class L1,L2,L3,L4 leaf
    class RL,HL,LL,BL lbl
    linkStyle 0,8,9,10,11 stroke:none
```

*Value flows upward. What this place is worth is settled by what the places one step away are worth.*

**THE IDEA, IN WORDS**

There is, and it is the most important idea in the subject. You do not have to look all the way to the end. You only have to look **one step**.

The value of standing where you are is the reward you pick up on the next leg, plus the value of wherever that leg leaves you — discounted, because it is one step further off. That is the whole idea. The far future is not ignored; it is already folded inside the value of the next place, which in turn folded in the value of the place after that.

Two complications make the real version longer, and neither is deep. You may not be certain which action you will take, so you average over your habit. And the world may not be certain where it will put you, so you average over its randomness too. Strip those two averages away and what remains is a single sentence.

**NOW THE SYMBOLS**

```text
value of here = reward on the next leg + γ · value of the next place
```

Written with the two averages put back in, this is the **Bellman equation**, and the long form found in textbooks is saying exactly the sentence above with "on average" attached twice.

| Part of the long form | Meaning |
|---|---|
| **the sum over a** | "averaged over which move I might make" — that is my habit π talking. |
| **the sum over s′, r** | "averaged over where the world might put me" — that is the transition probability talking. |
| **γ · v(s′)** | the value of the next place, shrunk because it is one step further away. |

> [!TIP]
> **THE MOMENT IT CLICKS**
>
> The Bellman equation is not a formula for computing something. It is a **consistency condition** — a statement that your numbers do not contradict each other. If your value for every place agrees with the values of its neighbours in this way, your numbers are correct. If they disagree, they are wrong and the disagreement tells you how to fix them. Chapter 4 is nothing but repeatedly fixing those disagreements until none are left.

### 3.6 What "best" actually means

**THE QUESTION IT ANSWERS**

We keep talking about the optimal policy. Optimal in what sense — fastest on average, most reliable, best on a good day?

**THE IDEA, IN WORDS**

Optimal has a precise and rather strong meaning here: a policy is optimal if its value is at least as high as every other policy's, **from every single starting point at once**. Not better on average across junctions — better, or equal, at each of them individually.

It is not obvious that such a policy should exist. It might have been the case that one way of driving was best from home and a different one best from the ring road, with no single habit winning everywhere. For the problems covered here, it turns out there is always at least one habit that is best everywhere simultaneously. That fact is what makes the search in Chapter 4 worth doing at all.

And the best habit has a pleasingly simple description. Instead of averaging over what you might do, take the best move available. The value of a place, if you drive perfectly, is the reward of the best next leg plus the discounted value of where that leg leaves you.

**NOW THE SYMBOLS**

```text
best value of here = the best move's ( reward + γ · value of where it leads )
```

> [!WARNING]
> **EASY TO MIX UP**
>
> Compare this against the equation in 3.5 and note the single difference: "**averaged over** what I might do" has become "**the best of** what I could do". Nothing else changed. One is the Bellman *expectation* equation, describing a habit you already have; the other is the Bellman *optimality* equation, describing the habit you wish you had. Mixing them up is the most common error in this part of the subject.

> [!TIP]
> **THE MOMENT IT CLICKS**
>
> Once you hold q\*(s,a) — the true value of every move under perfect driving — the problem is finished. You never need to plan, search or look ahead again. You stand where you are, look at the numbers for the moves available, and take the biggest one. All the difficulty has been moved into *getting* those numbers, which is what Chapters 4 and 5 are for.

### Where you are now

You now have the language the rest of the subject speaks: states, actions, transitions with their randomness, rewards, a discount, two kinds of value, and the one-step consistency rule that ties them together. Chapter 3 does not solve anything. It states the problem precisely enough that solving it becomes possible.

> [!TIP]
> **THE MOMENT IT CLICKS**
>
> Part 4 adds one assumption, and it is a generous one: you are handed the transitions. You know the exact odds of every road at every hour. With the Bellman equation from 3.5 in hand and the map on the table, you can work out the best way to drive without ever starting the car.

---

## 4 · Working it out at the kitchen table

*Chapter 4 — what becomes possible when somebody hands you the map.*

### 4.1 The generous assumption

**THE QUESTION IT ANSWERS**

Suppose you knew the exact odds of traffic on every road at every hour. Would you still need to drive?

**THE IDEA, IN WORDS**

No. Not once. If you genuinely know the transitions — the chance of each outcome for each move — then every question you could ask about driving can be answered on paper. You can work out what any habit is worth, compare habits, and find the best one, all without leaving the kitchen.

This is worth being clear-eyed about. The assumption is enormous and almost never true. Nobody hands you the odds of congestion on every road. What Chapter 4 gives you is not a practical algorithm so much as the shape of the right answer: it shows you what you would do if you knew everything, and Chapter 5 then works out how to approximate that when you know nothing.

> [!NOTE]
> **THE TECHNICAL NAME**
>
> computing the answer from a known model → **dynamic programming**, **DP**. "Programming" here means planning, not writing code. Doing it without driving is also called **planning**, as opposed to **learning**.

### 4.2 Working out what a habit is worth

**THE QUESTION IT ANSWERS**

You have a habit — always take the highway. What is it worth from each junction? The Bellman equation ties every junction's value to its neighbours', so none of them can be worked out first.

**THE IDEA, IN WORDS**

The way out of that circle is almost comically crude, and it works beautifully. Start by guessing. Set every junction's value to zero, which is certainly wrong, and do not worry about it.

Now go through every junction in turn and apply the Bellman equation from 3.5 once: replace each junction's value with the reward of the next leg plus the discounted value of where it leads, using your current, wrong numbers for those neighbours. One pass over all the junctions is called a **sweep**.

The numbers after one sweep are still wrong, but less wrong. After the second sweep, less wrong again. Each sweep lets real information travel one more step backwards from the destination into the rest of the map. Keep sweeping and the numbers stop moving — and when they stop moving, it is because every junction now agrees with its neighbours, which is precisely the condition that says your numbers are correct.

**THE PICTURE**

![Value estimates for four junctions (Home, Highway 8:05, Side street 8:05, Ring road) over sweeps 0 to 8. All start at 0 and fall, then flatten out: Home to about −40.6, Highway 8:05 to about −32.6, Side street 8:05 to about −35.5, Ring road to about −17.8. Annotated "they stop moving. that means they agree".](images/value-sweeps.png)

*Four junctions, settling over successive sweeps. Nothing clever is happening — the same one-step rule is applied over and over until the disagreements run out.*

> [!TIP]
> **THE MOMENT IT CLICKS**
>
> This is the trick to carry away from Chapter 4. A circular definition that cannot be solved directly becomes easy if you are willing to **guess, then repeatedly correct**. Almost every method in reinforcement learning is a variation on that move.

> [!NOTE]
> **THE TECHNICAL NAME**
>
> repeatedly sweeping to find a habit's values → **iterative policy evaluation**. In practice you stop when the largest change in any single value during a sweep falls below some small threshold **θ**.

> [!WARNING]
> **EASY TO MIX UP**
>
> Two sweep styles exist and they give different numbers partway through. In one, you compute all the new values from the old ones and swap them in together. In the other, you overwrite each value the moment you compute it, so later junctions in the same sweep already use the updated numbers. Both converge to the same answer; the second is usually faster. If you are computing values after one sweep by hand, which style you use changes the result.

### 4.3 Turning values into a better habit

**THE QUESTION IT ANSWERS**

You now know what your current habit is worth everywhere. How do you get a better habit out of that?

**THE IDEA, IN WORDS**

Stand at a junction and look at the moves available. For each one, add up what it would cost you and what the place it leads to is worth. You have those numbers now. Take the move with the best total, even if it is not what your habit says. Do that at every junction and you have a new habit.

The remarkable part is a guarantee: the new habit is never worse than the old one, anywhere. Not on average — at every junction individually. And unless the old habit was already the best possible, the new one is strictly better somewhere. You cannot go backwards by doing this, which is what makes the loop in the next section safe to run.

> [!NOTE]
> **THE TECHNICAL NAME**
>
> building a better habit by taking the best-looking move everywhere → **policy improvement**, and the guarantee that it cannot make things worse → the **policy improvement theorem**. Acting on the best-looking move is called acting **greedily** with respect to the current values.

### 4.4 The dance between the two steps

**THE QUESTION IT ANSWERS**

The new habit is better, but the values you computed describe the old one. Now what?

**THE PICTURE**

```mermaid
flowchart LR
    EV["<b>WORK OUT WHAT YOUR<br/>CURRENT HABIT IS WORTH</b>"]
    IM["<b>CHANGE THE HABIT TO<br/>TAKE THE BEST MOVES</b>"]
    EV -- "now I know what things are worth" --> IM
    IM -- "now my numbers are out of date again" --> EV
    classDef navy fill:#1f3a5f,stroke:#1f3a5f,color:#fff
    classDef teal fill:#1b998b,stroke:#1b998b,color:#fff
    class EV navy
    class IM teal
    linkStyle 0 stroke:#1f3a5f,stroke-width:3px,color:#1f3a5f
    linkStyle 1 stroke:#1b998b,stroke-width:3px,color:#1b998b
```

*Round and round until neither step changes anything. That is the answer.*

**THE IDEA, IN WORDS**

You go round again. Evaluate the new habit, which gives fresh values. Those fresh values reveal a still better habit. Which makes the values out of date again. Round and round. Each loop either improves the habit or leaves it unchanged, and there are only so many possible habits, so this cannot go on forever. When a full loop changes nothing — when the greedy habit with respect to your values turns out to be the habit you already had — you have arrived. Your numbers satisfy the Bellman optimality equation from 3.6, and the habit is optimal.

This pattern is so central that it has its own name, and it is worth knowing because it describes essentially every algorithm in the rest of the subject. Two processes, pulling against each other. One makes the numbers honest about the current habit. The other makes the habit greedy about the current numbers. Each one undermines the other slightly, and the only place where both are satisfied at once is the optimal solution.

> [!NOTE]
> **THE TECHNICAL NAME**
>
> the full loop → **policy iteration**. The general pattern of letting evaluation and improvement chase each other → **generalised policy iteration**, **GPI**. Monte Carlo control in Chapter 5 is GPI, and so is every method that comes after it.

### 4.5 The shortcut

**THE QUESTION IT ANSWERS**

Evaluating a habit all the way to convergence, just to throw it away and improve it, feels wasteful. Can you cut it short?

**THE IDEA, IN WORDS**

You can, drastically. It turns out you do not need accurate values to spot a better move — roughly right is usually enough to rank the options correctly. So instead of sweeping to convergence before improving, do one sweep and improve immediately.

And once you commit to that, the two steps collapse into a single operation. Rather than updating each junction's value using your current habit and then separately picking the best move, just update each junction's value to be the value of its best move, directly. Improvement is now baked into the update itself. There is no explicit habit being maintained at all during the computation — you read it off at the very end, once the values have settled.

**NOW THE SYMBOLS**

```text
new value of here = the best move's ( reward + γ · value of where it leads )
```

That is the Bellman optimality equation from 3.6, turned from a statement about the answer into an instruction you can run.

| | Policy iteration | Value iteration |
|---|---|---|
| **Each round** | Sweep until values converge, then improve | One sweep, with the best move built in |
| **Rounds needed** | Few — often a handful | More, but each is far cheaper |
| **Habit during the run** | Explicit; you always have one | None; you extract it only at the end |
| **Use it when** | Evaluation is cheap or you want the habit as you go | You just want the answer, quickly |

> [!WARNING]
> **EASY TO MIX UP**
>
> The only difference between the two update rules in this whole chapter is **average over my moves** versus **take the best move**. Everything else is identical. If you can state that difference out loud, you understand Chapter 4.

### 4.6 Why nobody can actually use this

**THE QUESTION IT ANSWERS**

If dynamic programming gives the exact optimal answer, why does the subject not simply go no further?

**THE IDEA, IN WORDS**

Two reasons, and both are fatal in practice.

- **You need the map, and you do not have it.** The method requires the probability of every outcome of every move. For a real problem, those numbers are exactly what you were trying to learn in the first place.
- **Every sweep touches every state.** That is fine for forty junctions. A board game has more positions than there are atoms worth counting, and most of them you will never see. Sweeping all of them is not slow — it is impossible.

So dynamic programming survives in this subject as a benchmark and a source of ideas rather than as a tool. The ideas it donates are the valuable part: guess then correct, evaluate then improve, and the one-step update. Chapter 5 keeps all three and drops the map.

> [!TIP]
> **THE MOMENT IT CLICKS**
>
> There is a third weakness worth naming because it is the one modern methods attack hardest: DP spends equal effort on every state, including ones you will never visit. A learner that actually drives only ever updates the junctions it passes through, which is a far better use of effort — and it is free, because driving is what it was doing anyway.

### Where you are now

With the map on the table, the problem is solved and solved exactly: guess the values, sweep until they agree, take the best move everywhere, repeat. The answer is correct and the method is unusable. Part 5 keeps the method and gives up the map.

---

## 5 · Learning it by driving it

*Chapter 5 — the map is taken away. This is the honest situation, and the first method you could actually use.*

### 5.1 Averaging whole journeys

**THE QUESTION IT ANSWERS**

Nobody will give you the odds of traffic on any road. You can still drive. Is driving enough?

**THE PICTURE**

```mermaid
flowchart LR
    subgraph Mon[" "]
        direction LR
        m0(( )) --- m1(( )) --- m2(( )) --- m3(( )) --- m4(( )) --- m5(( )) --- mt["Mon · total -38 min"]
    end
    subgraph Tue[" "]
        direction LR
        t0(( )) --- t1(( )) --- t2(( )) --- t3(( )) --- t4(( )) --- t5(( )) --- tt["Tue · total -45 min"]
    end
    subgraph Wed[" "]
        direction LR
        w0(( )) --- w1(( )) --- w2(( )) --- w3(( )) --- w4(( )) --- w5(( )) --- wt["Wed · total -31 min"]
    end
    subgraph Thu[" "]
        direction LR
        h0(( )) --- h1(( )) --- h2(( )) --- h3(( )) --- h4(( )) --- h5(( )) --- ht["Thu · total -52 min"]
    end
    subgraph Fri[" "]
        direction LR
        f0(( )) --- f1(( )) --- f2(( )) --- f3(( )) --- f4(( )) --- f5(( )) --- ft["Fri · total -36 min"]
    end
    AVG["<b>average of the totals = −40.4</b><br/><i>that is the value of starting at home</i>"]
    Mon ~~~ Tue ~~~ Wed ~~~ Thu ~~~ Fri
    mt --> AVG
    tt --> AVG
    wt --> AVG
    ht --> AVG
    ft --> AVG
    classDef step fill:#1f3a5f,stroke:#1f3a5f,color:#fff
    classDef end_ fill:#c0485d,stroke:#c0485d,color:#fff
    classDef tot fill:none,stroke:none,color:#1f3a5f
    classDef avg fill:#edf7f5,stroke:#1b998b,stroke-width:3px,color:#1b998b
    class m0,m1,m2,m3,m4,t0,t1,t2,t3,t4,w0,w1,w2,w3,w4,h0,h1,h2,h3,h4,f0,f1,f2,f3,f4 step
    class m5,t5,w5,h5,f5 end_
    class mt,tt,wt,ht,ft tot
    class AVG avg
    style Mon fill:none,stroke:none
    style Tue fill:none,stroke:none
    style Wed fill:none,stroke:none
    style Thu fill:none,stroke:none
    style Fri fill:none,stroke:none
```

*Five mornings, each a complete journey from home to arrival (the red dot is arrival). Each morning's total is measured; the average of the totals is the estimate.*

**THE IDEA, IN WORDS**

It is, and the method is so simple it feels like it must be missing something. The value of a junction was defined, back in Chapter 3, as the total future reward you expect from there. An expectation is just a long-run average. You cannot compute that average from a formula without the map — but you can *measure* it.

So: drive to work. Write down the total for the whole morning. Drive again tomorrow, write down that total. Do it enough times and average the totals. That average is your estimate of the value, and as the number of mornings grows it closes in on the truth. No model, no assumptions about the roads, nothing but experience.

One condition is strict, and it is the method's main cost. You must wait until the journey ends before you can use it, because the total is not known until you arrive. A drive that is still in progress teaches you nothing yet. This is why the method only applies to problems that finish — episodes with an end — and why it learns in slow, chunky lumps rather than continuously.

> [!NOTE]
> **THE TECHNICAL NAME**
>
> learning by averaging complete journeys → **Monte Carlo methods**. One complete journey → an **episode**. The total collected over it → the **return**, *G*, which is exactly the quantity you met in 1.3.

> [!IMPORTANT]
> **IF THIS DIDN'T EXIST**
>
> Without the ability to end, there is no return to average and the method has nothing to work with. That is the honest limitation, and it is the gap that later methods — the ones that learn from a single step rather than a whole journey — exist to close.

### 5.2 Counting a junction you passed twice

**THE QUESTION IT ANSWERS**

You looped back and went through the same junction twice in one morning. Does it give you one data point or two?

**THE PICTURE**

```mermaid
flowchart LR
    A["Home"] --> J1["Junction"] --> B["Highway"] --> J2["Junction"] --> C["Ring rd"] --> D["Arrive"]
    J1 -.- F["<b>FIRST visit</b><br/>count only this one"]
    J2 -.- E["<b>EVERY visit</b><br/>count this one too"]
    classDef navy fill:#1f3a5f,stroke:#1f3a5f,color:#fff
    classDef junc fill:#c77f0a,stroke:#c77f0a,color:#fff
    classDef arrive fill:#c0485d,stroke:#c0485d,color:#fff
    classDef first fill:none,stroke:none,color:#1b998b
    classDef every fill:none,stroke:none,color:#c77f0a
    class A,B,C navy
    class J1,J2 junc
    class D arrive
    class F first
    class E every
```

*You passed the same junction twice in one morning. Do both visits count, or only the first?*

**THE IDEA, IN WORDS**

Both answers are defensible and both are used. **First-visit** counts only the first time you arrive at a junction in a given morning, and ignores any later returns. **Every-visit** counts each arrival separately, each with its own total measured from that moment to the end.

In practice they converge to the same values, so the choice rarely matters for the final answer. It matters a great deal when you are working through a specific journey by hand, because the two give different numbers along the way — so always say which you are using before you start.

> [!WARNING]
> **EASY TO MIX UP**
>
> The return for a visit is counted from that visit *onwards*, not from the start of the morning. If you reach the junction halfway through, the minutes you already spent getting there are gone and do not belong in its value. Value always looks forward.

### 5.3 Why place-values suddenly stop being useful

**THE QUESTION IT ANSWERS**

In Chapter 4 you improved your habit by looking one move ahead. Can you still do that?

**THE IDEA, IN WORDS**

No, and this is the most important consequence of losing the map. Looking one move ahead requires knowing where each move would take you. That is precisely the information you no longer have.

So knowing the value of every junction is now close to useless. You might know the ring road is a wonderful place to be, and still have no idea which turn gets you there. The cure is to stop estimating the value of places and estimate the value of **moves** instead — the *q* numbers from 3.4. With a number attached to each move available right where you are standing, you can choose by comparing them, with no lookahead required at all.

> [!TIP]
> **THE MOMENT IT CLICKS**
>
> This is the quiet reason *q* appears everywhere in the rest of reinforcement learning while *v* fades into the background. *v* is enough when you have a model. The moment you lose the model, only *q* is directly actionable. That single fact shapes the whole field.

### 5.4 The problem with only driving what you like

**THE QUESTION IT ANSWERS**

To estimate the value of a move you have to make that move. What about the moves your habit never makes?

**THE IDEA, IN WORDS**

They stay unknown forever, and that is a serious problem. If your habit never takes the river road, you collect no data on the river road, so its estimate never improves, so your habit never has a reason to start taking it. The gap is self-sealing: a move you do not try cannot prove itself, and a move that cannot prove itself never gets tried.

This is the exploration problem from Chapter 1, back again and now with real teeth. There are two standard ways out.

The first is a theoretical fix: insist that every episode begins at a randomly chosen junction, with a randomly chosen first move, so every move gets sampled eventually by brute force. Clean, and useless in practice — you cannot teleport to a random junction to start your commute.

The second is the one that survives: keep a habit that is never quite certain. Mostly take the best move, but retain a permanent small chance of taking any other — exactly the ε-greedy idea from 2.4. Then every move keeps being sampled forever, because the habit itself refuses to become completely rigid.

> [!NOTE]
> **THE TECHNICAL NAME**
>
> starting every episode with a random state and action → **exploring starts**. A habit that always keeps some chance on every action → a **soft policy**, and the ε-greedy version is **ε-soft**.

> [!WARNING]
> **EASY TO MIX UP**
>
> There is a price, and it is permanent. A habit that keeps exploring can never be quite optimal, because it keeps deliberately making moves it knows are worse. The best you can reach is the best ε-soft habit — optimal among habits that always keep a little randomness. That is the trade you make for never going blind.

### 5.5 Learning from driving you did not do

**THE QUESTION IT ANSWERS**

Can you work out how good the careful habit is, while actually driving the adventurous one?

**THE PICTURE**

```mermaid
flowchart LR
    B["<b>THE DRIVING YOU ACTUALLY DO</b><br/>adventurous, tries odd routes"]
    T["<b>THE DRIVING YOU WANT TO JUDGE</b><br/>careful, always takes the best"]
    RW["<b>RE-WEIGHT EACH JOURNEY</b><br/><br/>a drive the careful one would rarely take counts for little;<br/>one it would often take counts for a lot"]
    B --> T
    B -.- RW -.- T
    classDef beh fill:#c77f0a,stroke:#c77f0a,color:#fff
    classDef tgt fill:#1b998b,stroke:#1b998b,color:#fff
    classDef rw fill:#f7f4fb,stroke:#6b4bb5,stroke-width:3px,color:#2b3138
    class B beh
    class T tgt
    class RW rw
    linkStyle 0 stroke:#1f3a5f,stroke-width:3px
```

**THE IDEA, IN WORDS**

Yes, and it neatly dissolves the dilemma in 5.4. The conflict there was that one habit had to do two jobs at once: explore widely enough to learn, and behave well enough to be worth learning about. Use two habits and each does one job. One does the driving and explores freely. The other is the one you are actually evaluating, and it never has to be driven at all.

The catch is that the data is biased. Your adventurous driving produces journeys that the careful habit would hardly ever take, so averaging them raw would tell you about the adventurer, not the careful driver. The repair is to weight each journey by how likely the careful habit would have been to produce it. A journey it would often take counts heavily. A journey it would almost never take counts for almost nothing.

| Term | Meaning |
|---|---|
| **behaviour policy** | The habit doing the actual driving. Adventurous on purpose, so the data covers everything. |
| **target policy** | The habit you are learning about. Can be strictly greedy, because it never has to drive. |
| **the weight** | How much more, or less, likely the target habit was to produce this journey than the behaviour habit was. Multiply the journey's total by it before averaging. |

> [!NOTE]
> **THE TECHNICAL NAME**
>
> learning about one habit while following another → **off-policy** learning; learning about the habit you are actually using → **on-policy**. The re-weighting → **importance sampling**, and the weight is the **importance-sampling ratio**, the product of the per-step probability ratios along the journey.

> [!WARNING]
> **EASY TO MIX UP**
>
> One requirement cannot be skipped: anything the target habit might do, the behaviour habit must sometimes do too. If the adventurer never takes the river road, no amount of re-weighting can tell you what the careful driver would get there. You cannot re-weight your way out of having no data.

> [!TIP]
> **THE MOMENT IT CLICKS**
>
> Off-policy learning is why an agent can learn the perfect way to play from recordings of mediocre play, and why experience can be stored up and reused long after the habit that generated it was abandoned. Nearly every modern deep reinforcement learning method is off-policy for exactly these reasons.

### 5.6 Monte Carlo against dynamic programming

**THE QUESTION IT ANSWERS**

Two methods, same goal. When does each win?

| | Dynamic programming (Ch 4) | Monte Carlo (Ch 5) |
|---|---|---|
| **Needs** | The full map of odds | Only the ability to try it |
| **Learns from** | Calculation, one step at a time | Complete journeys, start to finish |
| **Updates** | Every state, every sweep | Only the states you actually visited |
| **Can start learning** | Immediately | Only when a journey ends |
| **Uses its own estimates** | Yes — values built on other values | No — each total is measured, not predicted |
| **Main weakness** | The map almost never exists | Slow, noisy, needs journeys that end |

The fifth row is the subtle one and worth dwelling on. Dynamic programming builds each value on top of other *estimated* values, which lets it learn fast but means an error anywhere can contaminate everything. Monte Carlo never does this: every number it reports was actually measured from start to finish. That makes it unbiased and immune to a bad model, and also slow and noisy, because a single unlucky morning moves the average.

> [!TIP]
> **THE MOMENT IT CLICKS**
>
> Those two rows describe a genuine trade-off, not a winner and a loser. The methods that come after this mostly live in the middle: update after a single step like dynamic programming, but from real experience like Monte Carlo. Holding this comparison clearly in your head is what makes everything that follows feel inevitable rather than arbitrary.

### Where you are now

You have travelled from "nobody tells you the answer" to a method you could genuinely run: drive, record the totals, average them per move, keep a little randomness so nothing goes unexamined, and improve the habit as the numbers come in. No map required at any point.

---

## 6 · Connecting the dots

*The five chapters seen from a distance, as one idea rather than five.*

If you remember nothing else from this document, remember the next page. Everything you have read fits inside it.

```mermaid
flowchart TB
    TOP["<b>GUESS WHAT THINGS ARE WORTH,<br/>THEN ACT ON THE GUESS</b><br/><i>every method below is a different way of doing exactly this</i>"]
    C2["<b>CH 2<br/>Bandits</b>"]
    C3["<b>CH 3<br/>MDPs</b>"]
    C4["<b>CH 4<br/>DP</b>"]
    C5["<b>CH 5<br/>Monte Carlo</b>"]
    D2["no states<br/>no tomorrow"]
    D3["the language<br/>for everything"]
    D4["you have<br/>the map"]
    D5["no map,<br/>just driving"]
    M2["average the<br/>rewards per action"]
    M3["one-step<br/>consistency"]
    M4["sweep until the<br/>numbers agree"]
    M5["average whole<br/>journeys"]
    TOP --> C2
    TOP --> C3
    TOP --> C4
    TOP --> C5
    C2 --> C3 --> C4 --> C5
    C2 ~~~ D2 ~~~ M2
    C3 ~~~ D3 ~~~ M3
    C4 ~~~ D4 ~~~ M4
    C5 ~~~ D5 ~~~ M5
    classDef top fill:#1f3a5f,stroke:#1f3a5f,color:#fff
    classDef c2 fill:#c77f0a,stroke:#c77f0a,color:#fff
    classDef c3 fill:#1f3a5f,stroke:#1f3a5f,color:#fff
    classDef c4 fill:#6b4bb5,stroke:#6b4bb5,color:#fff
    classDef c5 fill:#1b998b,stroke:#1b998b,color:#fff
    classDef d2 fill:#fff,stroke:#c77f0a,color:#c77f0a
    classDef d3 fill:#fff,stroke:#1f3a5f,color:#1f3a5f
    classDef d4 fill:#fff,stroke:#6b4bb5,color:#6b4bb5
    classDef d5 fill:#fff,stroke:#1b998b,color:#1b998b
    classDef m fill:#f1f4f9,stroke:#c8d0dc,color:#2b3138
    class TOP top
    class C2 c2
    class C3 c3
    class C4 c4
    class C5 c5
    class D2 d2
    class D3 d3
    class D4 d4
    class D5 d5
    class M2,M3,M4,M5 m
```

*Left to right, each one is the previous with a single thing added or taken away.*

### The one thread

Every method in this subject does the same two things, over and over, in a loop:

- **Make the numbers honest.** Work out what your current way of behaving is actually worth. Dynamic programming does this by calculating; Monte Carlo does it by measuring; bandits do it by averaging rewards.
- **Make the behaviour greedy.** Given those numbers, start taking the moves that look best. This immediately makes the numbers out of date, which sends you back to the first step.

That is it. The chapters differ only in how the first step is carried out, and what information they are allowed to use while doing it. When you meet a new algorithm, the fastest way to understand it is to ask those two questions: *how does it estimate value, and how does it turn value into behaviour?*

### The same questions, answered five ways

| Question | Ch 2 | Ch 3 | Ch 4 | Ch 5 |
|---|---|---|---|---|
| **Does where I am matter?** | No | Yes | Yes | Yes |
| **Do I know the odds?** | — | Assumed given | Yes, fully | No |
| **What do I estimate?** | Q per action | v and q, defined | v, then the habit | q, from journeys |
| **Where does the number come from?** | Average of rewards | Definition only | Calculation | Measured totals |
| **Do I have to act to learn?** | Yes | — | No | Yes |
| **How do I improve?** | ε-greedy, UCB | — | Greedy on values | ε-greedy on q |

Read down the last two columns and the relationship between Chapters 4 and 5 becomes plain. They want the same thing and differ on exactly one row: whether the odds are known. Every other difference between them follows from that one.

### Six sentences that hold the subject together

1. **Nobody tells you the answer; you get a score and have to work backwards from it.** That is what makes this different from all other machine learning.
2. **Value is the sum of the future, not the pleasure of the moment.** Reward is what you feel now; value is what it leads to.
3. **New guess = old guess + step × surprise.** The shape of nearly every update you will ever see.
4. **The value of here is the next reward plus the discounted value of there.** One step is enough; the rest of the future is already folded in.
5. **Evaluate, then improve, then repeat.** Every algorithm in the subject is this loop with a different first step.
6. **You cannot learn about a move you never make.** Exploration is not an optional refinement; without it the whole thing quietly fails.

### What comes after this

You are now standing exactly where the interesting part begins. Chapter 4 learns from a model but cannot act; Chapter 5 learns from acting but must wait for the journey to end. The obvious question is whether you can have both — learn from real experience, like Monte Carlo, but update after every single step, like dynamic programming.

You can, and that idea is the hinge the rest of the field turns on. The step after that is to stop storing a separate number for every junction and have a network predict the values instead, which is where the word *deep* finally enters. Neither is covered in this document. But if the five chapters above feel like one connected story rather than five topics, you are ready for both.

> [!TIP]
> **THE MOMENT IT CLICKS**
>
> A test worth doing once, out loud, without notes: explain to someone why Chapter 4 needs a map and Chapter 5 does not, and what each gives up for that. If you can do it in two minutes, you understand this subject.
