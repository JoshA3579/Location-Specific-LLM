const input = document.getElementById('messageInput');
const container = document.getElementById('messagesContainer');

function sendMessage() { // Send user message and get AI response
    const message = input.value.trim();
    if (!message) return;
    
    // Add user message
    addMessage(message, 'user');
    input.value = '';
    
    // Simulate AI response
    setTimeout(() => {
        addMessage('This is a demo response. Connect to an AI API for real functionality.', 'ai');
    }, 500);
}

function addMessage(text, sender) { // sender: 'user' or 'ai'
    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${sender}`;
    messageDiv.innerHTML = `<div class="message-content">${escapeHtml(text)}</div>`;
    container.appendChild(messageDiv);
    container.scrollTop = container.scrollHeight;
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

input.addEventListener('keypress', (e) => {
    if (e.key === 'Enter') sendMessage();
});

// API stuff:

async function askAI(userInput){
    const response = await fetch("http://127.0.0.1:8000/ask", {
        method: 'POST', //POST = send data (more secure), GET = fetch data
        headers: {
            'Content-Type': 'application/json'
        }, // this says the format, json and stuff
        body: JSON.stringify({ question: userInput }) // requests paload
    });
    const data = await response.json(); // JSON response
    console.log("response: ", data.answer);
}