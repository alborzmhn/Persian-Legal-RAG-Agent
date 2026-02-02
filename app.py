import chainlit as cl
from rag_agent import run_agent

import os
print("CWD:", os.getcwd())
print("FILES:", os.listdir("."))


@cl.on_chat_start
async def on_chat_start():
    await cl.Message(
        content=(
            "سلام \n"
            "من یک ربات حقوقی مبتنی بر RAG هستم.\n"
            "سؤال حقوقی خود را وارد کنید؛ پاسخ فقط بر اساس متون قانونی بازیابی‌شده ارائه می‌شود."
        )
    ).send()


@cl.on_message
async def on_message(message: cl.Message):
    question = message.content.strip()

    if not question:
        await cl.Message(content="لطفاً یک سؤال معتبر وارد کنید.").send()
        return

    # Temporary message for better UX
    thinking_msg = cl.Message(content="در حال جستجو و تولید پاسخ...")
    await thinking_msg.send()

    try:
        result = run_agent(question)

        answer = result.get("answer", "اطلاعات مرتبطی یافت نشد.")
        contexts = result.get("raw_contexts", [])
        metas = result.get("contexts_meta", [])

        # Update the main message with the final answer
        thinking_msg.content = answer
        await thinking_msg.update()

    except Exception as e:
        thinking_msg.content = f"خطا در اجرای سیستم:\n{e}"
        await thinking_msg.update()
