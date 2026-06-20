# 1. Use the standard Python 3.9 image (Has C++ compilers built-in!)
FROM python:3.9

# 2. Set the working directory
WORKDIR /app

# 3. Copy requirements first for caching
COPY requirements.txt .

# 4. Install the Python libraries (scikit-surprise will now compile easily)
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy the rest of your code
COPY . .

# 6. Expose the port
EXPOSE 8000

# 7. Command to run FastAPI
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]