
## My honest opinion

**This is worth testing, but not yet worth a large investment.** I would pursue it as a tool that helps ski instructors teach—not as a general AI ski coach for everyone.

Your instructor connections and existing prototype are meaningful advantages. But the technology alone is not a defensible business: **Carv already sells a coach using sensors on both boots**, and several products already analyze ski video. Your opportunity is to make instructors more effective in a way they can see, trust, and charge for.

The founder-board assessment was **3 “fund if” votes**, with an average subjective score of **4.3/10**. The common concern: neither customer demand nor coaching effectiveness is proven yet.

## Competition is real

- [Carv](https://getcarv.com/products/carv): boot sensors and personalized coaching—the closest competitor.
- [SkiCoach](https://skicoach.app/): phone-only coaching, from €19.99 per season; it explicitly says it does **not** measure boot edge angle.
- [EDGIN](https://apps.apple.com/us/app/edgin-ski-video-analysis/id6754226666): video-based ski analysis; its US listing shows a $79.99 season pass.
- [Dartfish](https://www.dartfish.com/ski/): coach-led video analysis, starting at €7/month with annual billing.
- [Ski Goat](https://skigoat.app/): video analysis and a proposed ski-school workspace.

These products have different features and customers, so their prices are **reference points, not proof** of what Serbian schools will pay. Your possible advantage is a simple, local-language instructor workflow combining credible sensor measurements with visual explanations—but that remains a hypothesis.

## What I would build first

A narrow pilot:

> **After one run, show an instructor an understandable comparison of the skier’s left and right turns, so they can explain one improvement.**

Start with your existing boot sensors and instructor interpretation. Add manually recorded video if instructors find it helpful; defer automated video analysis and synchronization until you know they add value. Don’t promise that a higher edge angle means better skiing.

**Prefer on-phone/offline processing initially.** It avoids relying on slope connectivity and reduces video-upload and privacy complexity. A small backend can come later if schools need sharing, accounts, or reports. It does not need to be an either/or decision.

The biggest technical risk is **trustworthy measurement**. A small [field study](https://pmc.ncbi.nlm.nih.gov/articles/PMC8038258/) found promise in ski-mounted IMUs, but also meaningful roll-measurement precision limitations. Your boot setup must be validated independently on snow; phone video by itself should not automatically be treated as ground truth.

## Investment and time

These are **rough estimates, not supplier quotes**. Actual cash outlay can be lower if founders work unpaid, but their time still has an economic cost.

| Stage | Time | Approximate economic cost | Goal |
|---|---:|---:|---|
| Instructor pilot using your existing prototype | 2–4 months | **€13k–€40k**, including founder time | Prove measurement and lesson usefulness |
| More reliable, sellable MVP after the pilot | Additional 4–8 months | **€35k–€110k** | Support paying schools reliably |
| Total to a credible first commercial version | Roughly **6–12 months** | **€48k–€150k** | Assuming the pilot works |

Weather, access to skiing, team availability, and mobile/algorithm experience could change these substantially. This excludes the cost of building custom hardware at scale. I would **not** commit the whole amount now: set a small first-stage budget and release more only if the pilot succeeds.

## Revenue: a realistic way to think about it

There is no reliable forecast yet. The following is **scenario arithmetic**, not a prediction.

Assume a school pays **€900 per year**, receives three sensor pairs, and costs **€260 per contract** to supply and support initially. Assume fixed operating costs of **€5,000/month**, including some paid support but **not full salaries for four founders**.

| Annual paying schools | Annual revenue | Operating result |
|---:|---:|---:|
| 10 | €9,000 | **−€53,600** |
| 40 | €36,000 | **−€34,400** |
| 100 | €90,000 | **+€4,000** |

This excludes startup investment, tax, full founder pay, and many uncertainties. Under these assumptions, you need approximately **94 school contracts per year to break even**. Whether that many are reachable at this price is unknown; I would not assume Serbia alone is sufficient without counting and interviewing actual buyers.

The detailed model assumes **€45,000 pre-launch spending** and 10 first-year contracts. It produces a **€98,600 cumulative cash deficit** by the end of the first selling year. That figure is one deliberately explicit scenario—not a required budget or forecast. See the `financial model`.

### Sensors: sell or include?

For the pilot, I would **lend kits to schools for a paid seasonal pilot**, with clear responsibility for damage and returns. You retain control and learn how many kits a school actually needs.

At €30 each, a pair costs **€60 before** mounts, shipping, losses, support, and warranty. Giving them away permanently with a cheap subscription could consume your margin. Compare that model with selling the kit separately once you have real costs and renewal data.

## My recommended next decision

Over the next 2–4 months:

1. Interview **10–15 instructors and school owners** about their current lesson workflow and what they would pay to improve.
2. Run lessons with **2–3 schools**, including at least one paid pilot if possible.
3. Compare sensor output against an appropriate reference and have instructors assess whether it changes their coaching—not just whether the graphs look interesting.
4. Track setup failures, time to feedback, repeat use, and willingness to pay.

**Continue only if instructors repeatedly use it and at least some schools commit money.** If they like the graphs but won’t change their workflow or pay, simplify or stop.

The fuller `board assessment` and `competitor analysis` are available. An accountant should check the eventual payroll, tax, and company structure before you commit funds.
