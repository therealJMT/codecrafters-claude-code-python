import argparse
import json
import os
import subprocess
import sys

from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

    # Initialize conversation history
    messages = [{"role": "user", "content": args.p}]

    tools = [
        {
            "type": "function",
            "function": {
                "name": "Read",
                "description": "Read and return the contents of a file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {
                            "type": "string",
                            "description": "The path to the file to read.",
                        }
                    },
                    "required": ["file_path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "Write",
                "description": "Write content to a file",
                "parameters": {
                    "type": "object",
                    "required": ["file_path", "content"],
                    "properties": {
                        "file_path": {
                            "type": "string",
                            "description": "The path of the file to write to",
                        },
                        "content": {
                            "type": "string",
                            "description": "The content to write to the file",
                        },
                    },
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "Bash",
                "description": "Execute a shell command and return the output",
                "parameters": {
                    "type": "object",
                    "required": ["command"],
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "The shell command to execute",
                        }
                    },
                },
            },
        },
    ]

    # Agent loop
    while True:
        chat = client.chat.completions.create(
            model="anthropic/claude-haiku-4.5",
            messages=messages,
            tools=tools,
        )

        if not chat.choices or len(chat.choices) == 0:
            raise RuntimeError("no choices in response")

        message = chat.choices[0].message

        # Record assistant's response
        assistant_message = {
            "role": "assistant",
            "content": message.content or "",
        }
        # Add tool_calls if present
        if message.tool_calls:
            assistant_message["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in message.tool_calls
            ]
        messages.append(assistant_message)

        # Check for tool calls
        if not message.tool_calls or len(message.tool_calls) == 0:
            # No tool calls - final answer
            print(message.content)
            break

        # Execute each tool call and add results
        for tool_call in message.tool_calls:
            function_name = tool_call.function.name
            arguments = json.loads(tool_call.function.arguments)

            # Execute the tool
            if function_name == "Read":
                file_path = arguments["file_path"]
                try:
                    with open(file_path, "r") as f:
                        result = f.read()
                except FileNotFoundError:
                    result = f"Error: File '{file_path}' not found"
                except Exception as e:
                    result = f"Error: {str(e)}"

                # Add tool result to messages
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result,
                    }
                )
            elif function_name == "Write":
                file_path = arguments["file_path"]
                content = arguments["content"]
                try:
                    with open(file_path, "w") as f:
                        f.write(content)
                    result = f"Successfully wrote to '{file_path}'"
                except Exception as e:
                    result = f"Error: {str(e)}"

                # Add tool result to messages
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result,
                    }
                )
            elif function_name == "Bash":
                command = arguments["command"]
                try:
                    process = subprocess.run(
                        command, shell=True, capture_output=True, text=True, timeout=30
                    )
                    output = process.stdout
                    if process.stderr:
                        output += f"\nstderr: {process.stderr}"
                    if process.returncode != 0:
                        output += f"\nExit code: {process.returncode}"
                    result = output
                except subprocess.TimeoutExpired:
                    result = "Error: Command timed out after 30 seconds"
                except Exception as e:
                    result = f"Error: {str(e)}"

                # Add tool result to messages
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result,
                    }
                )


if __name__ == "__main__":
    main()
