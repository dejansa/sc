# CFO: illustrative school business

This is a scenario, not a forecast or quote. All amounts are EUR excluding VAT/sales tax. See [inputs and caveats](cfo-sources.md) and [numbers](numbers.json). The supplied calculator was run with JSON output because its report hardcodes dollar symbols.

## Summary

- At €900 per annual school contract and €260 estimated variable cost for three sensor pairs plus delivery allowances, contribution is €640 (71.1%). At a steady 100 contracts per year and €5,000 fixed costs per month, the operating margin is 4.4% (€4,000/year), before startup expenditure, taxes and full founder compensation.
- Year one assumes just 10 contracts: €9,000 cash receipts, €2,600 variable costs, €60,000 fixed costs, and a **€53,600 operating loss**. Including €45,000 pre-launch expenditure, cumulative cash deficit is €98,600. This is the model's minimum financing through the first year, not a full business runway or a claim that payback occurs then.
- Break-even is **94 annual contracts** (60,000 / 640 rounded up), not 94 individual skiers. At 100 contracts annually and unchanged costs, €4,000 annual operating surplus takes roughly 11.25 years to repay €45,000 startup spending if beginning at that scale; it does not repay the additional ramp-year deficit. No payback in the first year.
- Fixed costs and paid school volume drive the outcome. At only 10 contracts, even a substantial improvement in sensor cost cannot fix the gap.

## Year-one cash-style ramp

Months are relative to the beginning of sales, not calendar months. Each row counts new annual contracts, paid upfront. No renewals in this first year. Variable costs are charged in full as contracts are sold.

| Month | Contracts | Receipts | Operating result | Cumulative after startup |
|---:|---:|---:|---:|---:|
| 1 | 0 | €0 | -€5,000 | -€50,000 |
| 2 | 0 | €0 | -€5,000 | -€55,000 |
| 3 | 1 | €900 | -€4,360 | -€59,360 |
| 4 | 2 | €1,800 | -€3,720 | -€63,080 |
| 5 | 3 | €2,700 | -€3,080 | -€66,160 |
| 6 | 2 | €1,800 | -€3,720 | -€69,880 |
| 7 | 1 | €900 | -€4,360 | -€74,240 |
| 8 | 1 | €900 | -€4,360 | -€78,600 |
| 9 | 0 | €0 | -€5,000 | -€83,600 |
| 10 | 0 | €0 | -€5,000 | -€88,600 |
| 11 | 0 | €0 | -€5,000 | -€93,600 |
| 12 | 0 | €0 | -€5,000 | -€98,600 |

## Sensitivity

All changes apply separately, with other assumptions unchanged. Plan margin is the annual steady-state margin at 100 annual contracts, except the volume sensitivity scales plan and ramp.

| Case | Year-one operating result | Steady annual break-even |
|---|---:|---:|
| Base | -€53,600 | 94 contracts |
| Price -10% | -€54,500 | 110 contracts |
| Volume -20% | -€54,880 | 94 contracts |
| Unit cost +15% | -€53,990 | 100 contracts |

Three illustrative improvements, not recommendations until validated: raising price €900 to €1,000 improves year-one operating result by €1,000; selling 12 instead of 10 contracts improves it by €1,280; reducing fixed costs by €1,000/month improves it by €12,000. Savings and increased demand are not guaranteed and may change service quality or costs.

Board money conditions remain **unmet**: price, customer demand, full delivery cost and realistic staffing are not validated. An accountant should check entity structure, payroll and tax before money moves; this is not financial, tax or legal advice.
