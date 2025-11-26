Feature: Multi-Head Model Architecture
  As a machine learning engineer
  I want a single model with multiple task-specific heads
  So that I can get all predictions in one forward pass

  Scenario: Create multi-head model
    Given a list of 3 task names
    When I create a MultiTaskMobileBERT model
    Then the model should have a shared MobileBERT encoder
    And the model should have 3 task-specific classification heads
    And each head should output 2 classes (binary)

  Scenario: Forward pass returns all task predictions
    Given a multi-head model with 3 tasks
    And a batch of 2 text inputs
    When I run a forward pass without specifying a task
    Then I should get logits for all 3 tasks
    And each task should have logits of shape [2, 2]

  Scenario: Forward pass with specific task
    Given a multi-head model with 3 tasks
    And a batch of 2 text inputs
    When I run a forward pass for "task1" only
    Then I should get logits for "task1"
    And the logits should have shape [2, 2]

  Scenario: Loss computation for single task
    Given a multi-head model with 3 tasks
    And a batch of 2 text inputs with labels
    When I run a forward pass for "task1" with labels
    Then I should get a scalar loss value
    And the loss should be greater than 0

  Scenario: Predict function returns probabilities and predictions
    Given a multi-head model with 3 tasks
    And a batch of 2 text inputs
    When I call the predict function
    Then I should get predictions for all 3 tasks
    And each task should have probabilities of shape [2, 2]
    And each task should have predictions of shape [2]
    And predictions should be either 0 or 1

  Scenario: Model parameters are shared
    Given a multi-head model with 3 tasks
    When I count the model parameters
    Then the encoder parameters should be shared across all tasks
    And only the classification head parameters should be task-specific
    And the total parameters should be approximately 24.6 million
