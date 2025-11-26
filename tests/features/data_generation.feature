Feature: Data Generation with Length Diversity
  As a machine learning engineer
  I want to generate training data with diverse text lengths
  So that my model can handle inputs of varying lengths

  Background:
    Given a configuration file with length range 20 to 128 characters
    And a task definition for "image_processing_question"

  Scenario: Generate examples with varied lengths
    When I generate 100 examples
    Then the examples should have diverse lengths
    And at least 20% should be in the range 20-50 characters
    And at least 20% should be in the range 51-90 characters
    And at least 20% should be in the range 91-128 characters
    And no example should be empty
    And no example should exceed 128 characters

  Scenario: Length target distribution is applied
    Given I want to generate 60 examples
    When I calculate target length ranges for the batch
    Then I should get 60 length range tuples
    And the ranges should cover the full spectrum from 20 to 128
    And the ranges should be distributed across short, medium, and long categories

  Scenario: LLM receives length guidance
    Given I want to generate 20 examples with varied lengths
    When I create the prompt for the LLM
    Then the prompt should include counts for different length categories
    And the prompt should mention "very brief" for short texts
    And the prompt should mention "medium" for medium texts
    And the prompt should mention "longer" for long texts

  Scenario: Generated examples are filtered by length
    Given the LLM returns 10 examples
    And some examples exceed the max length of 128 characters
    When I filter the examples
    Then only examples within the max length should be kept
    And examples that are too long should be discarded

  Scenario: Validation reports length distribution
    Given I have generated 1000 positive and 1000 negative examples
    When I run validation
    Then I should see a histogram of length distributions
    And I should see mean, median, min, max, and std dev
    And the histogram should show counts for ranges: 0-30, 31-60, 61-90, 91-120, 120+
