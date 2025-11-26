Feature: Multi-Task Training
  As a machine learning engineer
  I want to train all task heads simultaneously
  So that they benefit from shared representations

  Scenario: Dataset loads examples from all tasks
    Given training data for 3 tasks
    And each task has 100 positive and 100 negative examples
    When I create a multi-task dataset
    Then the dataset should contain 600 total examples
    And examples should be shuffled across tasks

  Scenario: Batch contains mixed tasks
    Given a multi-task dataset with 3 tasks
    When I sample a batch of 16 examples
    Then the batch should contain examples from multiple tasks
    And each example should have its task name labeled

  Scenario: Training loop handles mixed-task batches
    Given a multi-head model with 3 tasks
    And a batch with examples from 2 different tasks
    When I run one training step
    Then the loss should be computed for both tasks
    And the loss should be the sum of per-task losses
    And gradients should update both shared encoder and task heads

  Scenario: Validation computes per-task metrics
    Given a multi-head model with 3 tasks
    And validation data for all tasks
    When I run validation
    Then I should get overall accuracy
    And I should get per-task accuracy for all 3 tasks
    And I should get per-task example counts

  Scenario: Model saves with task names
    Given a trained multi-head model with 3 tasks
    When I save the model to a directory
    Then the directory should contain model weights
    And the directory should contain a task_names.json file
    And the task_names.json should list all 3 tasks

  Scenario: Model loads with correct architecture
    Given a saved model directory with task names
    When I load the model
    Then it should restore the multi-head architecture
    And it should have the correct number of task heads
    And the task names should match the saved configuration
