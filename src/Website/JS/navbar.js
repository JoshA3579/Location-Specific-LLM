
function setActiveNavByPageTitle() {
    const pageTitle = document.title;
    
    if (pageTitle.includes('Settings')) { // only 2 pages so a simple if-else works
        const settingsNav = document.getElementById('settings');
        const homeNav = document.getElementById('home');
        if (settingsNav) {
            settingsNav.classList.add('active');
            homeNav.classList.remove('active');
        }
        else{
            settingsNav.classList.remove('active');
            homeNav.classList.add('active');

        }
    }
}
function goToChatPage() {
// Navigate to chat page
window.location.href = 'ChatPage.html';
}

function goToSettings() {
// Navigate to settings page
window.location.href = 'Settings.html';
}

$(function(){ 
    $("#navbar").load("../HTML/navbar.html");  // load the navbar html into the dib
});

// Call this function when the page loads
//document.addEventListener('DOMContentLoaded', setActiveNavByPageTitle);