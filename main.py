from dotenv import load_dotenv
import os
load_dotenv()

def main():
    print(os.environ.get("HUGGINGFACE_API_TOKEN"))
    print("Hello from langchain!")


if __name__ == "__main__":
    main()
