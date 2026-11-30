# US GAAP Tag Selection Rules

## Key Principles
1. **Debt Instruments**: Use `DebtInstrumentFaceAmount` for principal amounts, `DebtInstrumentInterestRateStatedPercentage` for stated interest rates, and `DebtInstrumentUnamortizedDiscount` for unamortized discounts.
2. **Line of Credit Facilities**: Use `LineOfCreditFacilityMaximumBorrowingCapacity` for maximum capacity, `LineOfCreditFacilityCurrentBorrowingCapacity` for current capacity, and `LineOfCredit` for general references to credit facilities.
3. **Interest Rates**: Use `DebtInstrumentInterestRateEffectivePercentage` for effective rates and `DebtInstrumentBasisSpreadOnVariableRate1` for variable rate spreads.
4. **Letters of Credit**: Use `LettersOfCreditOutstandingAmount` for outstanding amounts.
5. **Derivatives**: Use `DerivativeNotionalAmount` for notional amounts of derivatives like interest rate swaps.

## Common Errors and Corrections
- **Error**: Confusing `LineOfCredit` with `LineOfCreditFacilityMaximumBorrowingCapacity`. 
  **Fix**: Use `LineOfCreditFacilityMaximumBorrowingCapacity` when the sentence explicitly mentions maximum capacity.
- **Error**: Using `DebtInstrumentFaceAmount` for interest rates. 
  **Fix**: Use `DebtInstrumentInterestRateStatedPercentage` for interest rates.
- **Error**: Misclassifying `DebtInstrumentUnamortizedDiscount` as `DebtInstrumentFaceAmount`. 
  **Fix**: Use `DebtInstrumentUnamortizedDiscount` for unamortized discounts on debt instruments.
- **Error**: Confusing `LineOfCreditFacilityCurrentBorrowingCapacity` with `LineOfCreditFacilityMaximumBorrowingCapacity`. 
  **Fix**: Use `LineOfCreditFacilityCurrentBorrowingCapacity` for current capacity and `LineOfCreditFacilityMaximumBorrowingCapacity` for maximum capacity.
- **Error**: Using `DebtInstrumentFaceAmount` for notional amounts of derivatives. 
  **Fix**: Use `DerivativeNotionalAmount` for derivatives like interest rate swaps.

## Examples
- **Example 1**: Sentence: "The Company has a $1.99 billion revolving credit facility." 
  **Tag**: `LineOfCreditFacilityMaximumBorrowingCapacity`
- **Example 2**: Sentence: "The interest rate on the loan is 8.375%." 
  **Tag**: `DebtInstrumentInterestRateStatedPercentage`
- **Example 3**: Sentence: "The unamortized discount on the debt is $1.6 million." 
  **Tag**: `DebtInstrumentUnamortizedDiscount`
- **Example 4**: Sentence: "The total notional of the interest rate swaps is $300.0 million." 
  **Tag**: `DerivativeNotionalAmount`
- **Example 5**: Sentence: "Outstanding letters of credit totaled $12.5 million." 
  **Tag**: `LettersOfCreditOutstandingAmount`

## Additional Guidance
- **Error**: Using `LineOfCreditFacilityMaximumBorrowingCapacity` for current borrowing capacity. 
  **Fix**: Use `LineOfCreditFacilityCurrentBorrowingCapacity` when the sentence refers to the current capacity of a credit facility.
- **Error**: Using `DebtInstrumentFaceAmount` for the redemption price of a debt instrument. 
  **Fix**: Use `DebtInstrumentRedemptionPricePercentage` for the redemption price as a percentage of the par value.
- **Error**: Confusing `DebtInstrumentBasisSpreadOnVariableRate1` with `DebtInstrumentInterestRateStatedPercentage`. 
  **Fix**: Use `DebtInstrumentBasisSpreadOnVariableRate1` for variable rate spreads and `DebtInstrumentInterestRateStatedPercentage` for fixed interest rates.
- **Error**: Using `LineOfCredit` for maximum borrowing capacity. 
  **Fix**: Use `LineOfCreditFacilityMaximumBorrowingCapacity` when the sentence explicitly mentions the maximum capacity of a credit facility.
- **Error**: Using `DebtInstrumentFaceAmount` for the notional amount of a derivative. 
  **Fix**: Use `DerivativeNotionalAmount` for the notional amount of derivatives like interest rate swaps.

## Updated Examples
- **Example 6**: Sentence: "The current borrowing capacity under the credit facility is $126.7 million." 
  **Tag**: `LineOfCreditFacilityCurrentBorrowingCapacity`
- **Example 7**: Sentence: "The redemption price of the 2027 Notes is 102.333% of par." 
  **Tag**: `DebtInstrumentRedemptionPricePercentage`
- **Example 8**: Sentence: "The variable rate spread on the loan is 1.20% over LIBOR." 
  **Tag**: `DebtInstrumentBasisSpreadOnVariableRate1`
- **Example 9**: Sentence: "The maximum borrowing capacity of the credit facility is $1.99 billion." 
  **Tag**: `LineOfCreditFacilityMaximumBorrowingCapacity`
- **Example 10**: Sentence: "The notional amount of the interest rate swaps is $300.0 million." 
  **Tag**: `DerivativeNotionalAmount`