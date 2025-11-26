Feature: Configuration Management
  As a user of the system
  I want to define tasks in a YAML file
  So that I can easily configure multi-task classification

  Scenario: Load valid configuration
    Given a valid YAML configuration file
    When I load the configuration
    Then it should parse successfully
    And it should contain LLM settings
    And it should contain model settings
    And it should contain data settings
    And it should contain deployment settings
    And it should contain a list of tasks

  Scenario: Parse task definitions
    Given a configuration with 4 tasks
    When I load the configuration
    Then I should have 4 task objects
    And each task should have an id
    And each task should have a description
    And each task should have positive_instruction
    And each task should have negative_instruction

  Scenario: Task-specific example count override
    Given a configuration with default examples_per_class of 1000
    And a task with examples_per_class of 500
    When I get the examples count for that task
    Then it should return 500

  Scenario: Task without override uses default
    Given a configuration with default examples_per_class of 1000
    And a task without examples_per_class specified
    When I get the examples count for that task
    Then it should return 1000

  Scenario: Retrieve task by ID
    Given a configuration with multiple tasks
    When I request task "image_processing_question"
    Then I should get the correct task object
    And it should have the expected description
