const input = document.getElementById('messageInput');
const container = document.getElementById('messagesContainer');
const messageHistory = []; // Track conversation history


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
    if (e.key === 'Enter'){
        //console.log("enter pressed")
        addQuery()
        askAI()
    }
});

// API stuff:
function addQuery(){ // adds user question to chatbox
    console.log("addQuery")

    const settings = JSON.parse(localStorage.getItem("userSettings"));
    //alert(settings)


    userInput = document.getElementById('messageInput').value //textbox value
    const messageDiv = document.createElement('div'); 
    messageDiv.className = `message user`; // user class
    messageDiv.innerHTML = `<div class="message-content">${escapeHtml(userInput)}</div>`;
    messageHistory.push({ role: 'user', content: userInput }); // updates history
    console.log(messageHistory)

    messages = document.getElementById('messagesContainer');
    messages.appendChild(messageDiv); // adds users question
    messages.scrollTop = messages.scrollHeight;
}
async function askAI(){ // fetches response from API
    console.log("askAI")
    userInput = document.getElementById('messageInput').value //textbox value
    document.getElementById('messageInput').value = "" // clear textbox

    settings = JSON.parse(localStorage.getItem("userSettings"));
    
    // General preprocessing:
    userInput = userInput.trim(); 
    console.log("final prompt:", userInput);
    // API stuff:
    const response = await fetch("http://127.0.0.1:8000/ask", {
        method: 'POST', //POST = send data (more secure), GET = fetch data
        headers: {
            'Content-Type': 'application/json'
        }, // this says the format, json and stuff
        body: JSON.stringify({ 
            question: userInput,    // ← "question"
            history: messageHistory.slice(-2),
            settings: settings
        }) // requests payload
    });

    if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`);
    }

    const data = await response.json(); // JSON response
    console.log("response.json(): ", data.answer);
    addResponse(data.answer);

}

function promptBegin(){ // gets form data from localStorage and formats prompt, may convert to backend later
    console.log("promptBegin")
    const savedData = localStorage.getItem('settingsData'); // form data
    promptBeginning = "<THE CONTEXT> Provide financial advice for a university student based on the following user settings. If data in additional fields is irrelevant, do not consider them: <USER SPECIFIC DETAILS>\n"
    if (savedData) {
        const data = JSON.parse(savedData);
        for (const [key, value] of Object.entries(data)){
            promptBeginning += `${key}: ${value}\n`
        }
        return promptBeginning;
    }else{
        alert("settings section is empty / or not working!")
        return userInput;
    }
}
function promptPreprocessing(userInput){ // the main preprossessing function
    userInput = "<QUESTION> This is the user question: "+userInput+"\n"
    return userInput;
}
function promptEnding(){ // NOTE: this function is a bit redundant
    return "\n <END FORMAT> Include a referencing section at the end with credible sources used or for further reading. DO NOT INCLUDE ANY OF THE TAGS IN THE RESPONSE, only the response"
}
function addResponse(text){ // adds AI response to chatbox
    const messageDiv = document.createElement('div');
    messageDiv.className = `message ai`;
    messageDiv.innerHTML = `<div class="message-content">${escapeHtml(text)}</div>`;
    messageHistory.push({ role: 'assistant', content: text }); // updates history
    messages = document.getElementById('messagesContainer');
    messages.appendChild(messageDiv);
    messages.scrollTop = messages.scrollHeight;
}


function returnLocationArea(){ // function to get location area and return places nearby
    const savedData = localStorage.getItem('settingsData'); // form data
}
