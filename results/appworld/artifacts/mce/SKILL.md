# Skill Overview

## Context-Engineering Procedure for AppWorld ReAct

### 1. Error Analysis
- **Identify Common Errors**: Analyze training_rollout records to identify patterns in incorrect predictions. Focus on API misuse, parameter mismatches, and incorrect app name references.
- **Categorize Errors**: Group errors by type (e.g., API call errors, parameter errors, app name errors) and severity (e.g., critical, minor).
- **Trace to Root Cause**: For each error, determine whether it stems from incorrect API usage, missing documentation, or misunderstanding of the task.

### 2. Representation
- **Create API Rule Files**: Write concise markdown files that document API usage rules, including correct parameters, expected outputs, and common pitfalls.
- **Include Examples**: Provide examples of correct and incorrect API calls, along with explanations of why they are correct or incorrect.
- **Use Headings and Separators**: Organize the files with clear headings and separators to ensure readability and ease of retrieval.

### 3. Retrieval
- **Index by App and API**: Create an index of API rules and examples, organized by app name and API name for quick retrieval.
- **Use Searchable Keywords**: Include searchable keywords in the files to enable efficient lookup during task-solving.
- **Link to API Docs**: Provide direct links to the API documentation for each app and API, if available.

### 4. Update/Pruning
- **Iterative Updates**: Regularly update the files based on new training_rollout data and error observations.
- **Prune Redundant Information**: Remove outdated or redundant information to keep the files concise and focused on actionable insights.
- **Validate Updates**: Ensure that all updates are validated against the training_rollout data to avoid introducing new errors.

### 5. Generalization Checks
- **Test Across Apps**: Ensure that the rules and examples are applicable across different apps and APIs.
- **Simulate Edge Cases**: Include edge cases in the files to ensure that the rules can handle a wide range of scenarios.
- **Validate Against Validation Scores**: Use aggregate validation scores to ensure that the rules and examples improve overall performance.

### 6. Reusable API Rules and Checklists
- **API Usage Checklist**: Create a checklist for each API that includes required parameters, expected outputs, and common errors.
- **App-Specific Rules**: Write app-specific rules that address unique aspects of each app's API.
- **Common Pitfall Checklist**: Create a checklist of common pitfalls and how to avoid them.

### 7. File Management
- **Keep Files Concise**: Ensure that all files are within the 12000-byte limit and use clear, concise language.
- **Use Filenames Strategically**: Use descriptive filenames to make it easy to locate specific files.
- **Track File Changes**: Keep track of changes to files to ensure that updates are properly documented and versioned.

This procedure ensures that the context-engineering process is systematic, evidence-based, and focused on improving the task-solving capabilities of the AppWorld ReAct solver.