const settingsForm = document.getElementById('settingsForm');
if (settingsForm) {
    settingsForm.addEventListener('submit', function(e) { // form submission
        e.preventDefault();
        const formData = new FormData(this);
        // Add form submission logic here
        console.log('Form submitted with data:', Object.fromEntries(formData));
        alert('Settings saved successfully!');
    });
}
// Save form data to localStorage
const formDataObj = Object.fromEntries(formData);
localStorage.setItem('settingsData', JSON.stringify(formDataObj)); // Save data

// Retrieve and populate form on page load
window.addEventListener('load', function() {
    const savedData = localStorage.getItem('settingsData');
    if (savedData) {
        const data = JSON.parse(savedData);
        Object.entries(data).forEach(([key, value]) => {
            const field = settingsForm.elements[key];
            if (field) field.value = value;
        });
    }
});