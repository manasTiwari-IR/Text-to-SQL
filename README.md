# Text-to-SQL Assignment

A simple app that converts natural language prompts into SQL queries.

## Files
- `index.html`: Frontend UI
- `agent.py`: FastAPI backend for SQL generation
- `requirements.txt`: Python dependencies

## How to Run
1. Open CMD in this folder.
2. Install dependencies:
   - `pip install -r requirements.txt`
3. Create a `.env` file in the project root with:
   ```env
   GOOGLE_API_KEY2=your_api_key_here
   ```
4. Start backend:
   - `python agent.py`
5. For Frontend, run a simple HTTP server:
   - `python -m http.server 5500`
   Or use any live server extension in your code editor.
6. If using the HTTP server, open your browser and navigate to:
   - `http://localhost:5500/index.html`

## How it Works
1. User enters a natural language query in the textarea.
2. On clicking "Generate SQL", the frontend sends the query to the FastAPI backend.
3. The backend processes the query using a language model and returns the generated SQL or an error message.
4. The frontend displays the generated SQL or error message to the user.