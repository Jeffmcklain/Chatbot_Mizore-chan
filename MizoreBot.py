import os
import logging
from dotenv import load_dotenv
import google.generativeai as genai
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
import matplotlib.pyplot as plt
import numpy as np
from io import BytesIO

# Cargar variables de entorno
load_dotenv()

# Configurar logging
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)

# Configurar Gemini AI
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
TELEGRAM_TOKEN = os.getenv('TELEGRAM_BOT_TOKEN')

# Verificar si las variables de entorno se han cargado correctamente
if not GEMINI_API_KEY or not TELEGRAM_TOKEN:
    logging.error("Las variables de entorno GEMINI_API_KEY o TELEGRAM_BOT_TOKEN no están configuradas.")
    exit()

genai.configure(api_key=GEMINI_API_KEY)

# Configuración del modelo de Gemini
generation_config = {
    "temperature": 0.2,
    "top_p": 0.8,
    "top_k": 70,
    "max_output_tokens": 1024,
}

safety_settings = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_MEDIUM_AND_ABOVE"},
]

# Creamos un diccionario para almacenar el historial de conversación por usuario
chat_sessions = {}

# ---

### Funciones de Gemini y manejo de mensajes

async def get_gemini_response(prompt, user_id):
    try:
        if user_id not in chat_sessions:
            chat_sessions[user_id] = genai.GenerativeModel(
                model_name="gemini-1.5-flash",
                generation_config=generation_config,
                safety_settings=safety_settings
            ).start_chat(history=[])
            logging.info(f"Nueva sesión de chat creada para el usuario {user_id}")

        chat = chat_sessions[user_id]
        response = await chat.send_message_async(prompt)
        return response.text
    except Exception as e:
        logging.error(f"Error con Gemini AI para el usuario {user_id}: {e}")
        return "Lo siento, hubo un error al procesar tu solicitud."

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_message = update.message.text
    user_id = update.message.from_user.id
    
    logging.info(f"Usuario {user_id}: {user_message}")
    
    await update.message.chat.send_action(action="typing")
    
    response = await get_gemini_response(user_message, user_id)
    
    if len(response) > 4096:
        for x in range(0, len(response), 4096):
            await update.message.reply_text(response[x:x+4096])
    else:
        await update.message.reply_text(response)

# ---

### Comandos del bot

async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "¡Hola! Soy un chatbot impulsado por Gemini AI. Puedes preguntarme cualquier cosa y trataré de ayudarte."
    )

async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    help_text = """
🤖 **Comandos disponibles:**
/start - Iniciar el bot
/help - Mostrar esta ayuda
/clear - Limpiar el historial de conversación
/plot <tipo> <datos> - Crear un gráfico. Ejemplo: `/plot line 1,2,3,4`

💡 **Características:**
- Respuestas inteligentes usando Gemini AI
- Soporte para conversaciones contextuales
- Procesamiento de texto avanzado
- Generación de gráficos personalizados

¡Escribe cualquier mensaje y conversemos!
    """
    await update.message.reply_text(help_text, parse_mode='Markdown')

async def clear_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_id = update.message.from_user.id
    if user_id in chat_sessions:
        del chat_sessions[user_id]
        logging.info(f"Historial de conversación del usuario {user_id} limpiado.")
        await update.message.reply_text("Historial de conversación limpiado. ¡Puedes empezar una nueva conversación!")
    else:
        await update.message.reply_text("No hay historial de conversación para limpiar.")

# ---

### Funcionalidad para generar gráficos

async def plot_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Genera y envía un gráfico basado en los datos proporcionados por el usuario.
    Ejemplo: /plot line 1,2,3 4,5,6
    """
    if not context.args:
        await update.message.reply_text("Uso: `/plot <tipo_de_grafico> <datos>`. Tipos soportados: `line`, `bar`, `pie`. Ejemplo: `/plot line 1,2,3,4`", parse_mode='Markdown')
        return

    plot_type = context.args[0].lower()
    data_str = " ".join(context.args[1:])

    if not data_str:
        await update.message.reply_text("Por favor, proporciona datos para el gráfico.")
        return

    try:
        # Se reemplazan comas por espacios para manejar ambos formatos y se eliminan espacios extra
        data = [float(x) for x in data_str.replace(",", " ").split()]
        if not data:
            raise ValueError
    except (ValueError, IndexError):
        await update.message.reply_text("Formato de datos incorrecto. Asegúrate de usar números separados por comas o espacios. Ejemplo: `1,2,3,4`")
        return

    await generate_and_send_plot(update, plot_type, data)

async def generate_and_send_plot(update: Update, plot_type: str, data: list):
    """
    Genera y envía un gráfico al usuario basado en el tipo y datos provistos.
    """
    await update.message.chat.send_action(action="upload_photo")
    
    plt.style.use('seaborn-v0_8-darkgrid')
    plt.figure(figsize=(8, 6))

    title = ""
    
    if plot_type == 'line':
        if len(data) < 2:
            await update.message.reply_text("Se necesitan al menos dos puntos para un gráfico de línea.")
            plt.close()
            return
        plt.plot(data, marker='o')
        title = "Gráfico de Línea"
        plt.xlabel('Índice')
        plt.ylabel('Valor')

    elif plot_type == 'bar':
        plt.bar(range(len(data)), data)
        title = "Gráfico de Barras"
        plt.xlabel('Categoría')
        plt.ylabel('Valor')
    
    elif plot_type == 'pie':
        if len(data) < 2:
            await update.message.reply_text("Se necesitan al menos dos valores para un gráfico de pastel.")
            plt.close()
            return
        plt.pie(data, labels=[f'Slice {i+1}' for i in range(len(data))], autopct='%1.1f%%', startangle=90)
        plt.axis('equal')
        title = "Gráfico de Pastel"
    
    else:
        await update.message.reply_text("Tipo de gráfico no válido. Tipos soportados: `line`, `bar`, `pie`.")
        plt.close()
        return

    plt.title(title)
    
    bio = BytesIO()
    plt.savefig(bio, format='png')
    bio.seek(0)
    
    await update.message.reply_photo(photo=bio, caption=f"Aquí tienes tu {title.lower()} personalizado. 📈")
    
    plt.close()

# ---

### Manejo de errores y función principal

async def error_handler(update: Update, context: ContextTypes.DEFAULT_TYPE):
    logging.error(f"Update {update} caused error {context.error}")
    if update and update.message:
        await update.message.reply_text("Lo siento, ocurrió un error inesperado.")

def main():
    application = Application.builder().token(TELEGRAM_TOKEN).build()
    
    # Añadir handlers
    application.add_handler(CommandHandler("start", start_command))
    application.add_handler(CommandHandler("help", help_command))
    application.add_handler(CommandHandler("clear", clear_command))
    application.add_handler(CommandHandler("plot", plot_command))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    
    application.add_error_handler(error_handler)
    
    logging.info("Bot iniciado...")
    application.run_polling(allowed_updates=Update.ALL_TYPES)

if __name__ == "__main__":
    main()