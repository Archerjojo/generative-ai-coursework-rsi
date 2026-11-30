# AppWorld API Rules and Checklists

## Venmo API Rules

### Login
- Use `apis.venmo.login(username='email', password='password')` to obtain an access token.
- Ensure the username is the email address and the password is retrieved from `apis.supervisor.show_account_passwords()`.

### Show Transactions
- Use `apis.venmo.show_transactions(access_token=token, direction='received', min_created_at='YYYY-MM-DD', user_email='email')` to retrieve received transactions.
- The `min_created_at` parameter should be a date string in `YYYY-MM-DD` format.
- The `user_email` parameter should be the email of the contact.

### Create Transaction Comment
- Use `apis.venmo.create_transaction_comment(access_token=token, transaction_id='id', comment='message')` to add a comment to a transaction.
- Ensure the `transaction_id` is valid and the `access_token` is current.

### Like Transaction
- Use `apis.venmo.like_transaction(access_token=token, transaction_id='id')` to like a transaction.
- Ensure the `transaction_id` is valid and the `access_token` is current.

### Show Sent Payment Requests
- Use `apis.venmo.show_sent_payment_requests(access_token=token, status='approved')` to retrieve approved payment requests.
- Filter by the receiver's email to find the specific payment request.

### Create Transaction (Refund)
- Use `apis.venmo.create_transaction(access_token=token, receiver_email='email', amount='value', description='message')` to send a refund.
- The `amount` should be the same as the original payment request.
- The `description` should indicate the reason for the refund.

## Phone API Rules

### Login
- Use `apis.phone.login(username='phone_number', password='password')` to obtain an access token.
- Ensure the username is the phone number and the password is retrieved from `apis.supervisor.show_account_passwords()`.

### Search Contacts
- Use `apis.phone.search_contacts(access_token=token, query='name', relationship='type')` to find contacts.
- The `query` parameter is the name of the contact.
- The `relationship` parameter specifies the type of relationship (e.g., 'coworker', 'friend', 'roommate').

### Show Profile
- Use `apis.phone.show_profile(email='email')` or `apis.phone.show_profile(phone_number='number')` to retrieve profile information.
- Provide either an email or a phone number.

## File System API Rules

### Login
- Use `apis.file_system.login(username='email', password='password')` to obtain an access token.
- Ensure the username is the email address and the password is retrieved from `apis.supervisor.show_account_passwords()`.

### Show Directory
- Use `apis.file_system.show_directory(access_token=token, directory_path='path', entry_type='files', recursive=True)` to list files in a directory.
- The `directory_path` should be the path to the directory (e.g., `"~/bills/"`).
- The `entry_type` should be 'files' to list files only.

### Show File
- Use `apis.file_system.show_file(access_token=token, file_path='path')` to retrieve the content of a file.
- The `file_path` should be the path to the file.

## General Checklists

### API Usage Checklist
- Always ensure you have a valid access token before making API calls.
- Use the correct parameters for each API method.
- Handle pagination when retrieving paginated results (e.g., using `page_index`).
- Validate the response data to ensure it matches the expected format.

### Common Pitfall Checklist
- **Authentication Errors**: Ensure you are using the correct username and password for each app.
- **Invalid Parameters**: Check that all required parameters are provided and in the correct format.
- **Pagination**: Use a loop to handle paginated results and avoid missing data.
- **Date Formatting**: Use `YYYY-MM-DD` format for date parameters.
- **Email vs. Phone Number**: Provide either an email or a phone number when required, not both.
- **Access Token Expiry**: Ensure the access token is valid and not expired.
- **API Method Mismatch**: Use the correct API method for the task (e.g., `show_transactions` vs. `create_transaction`).