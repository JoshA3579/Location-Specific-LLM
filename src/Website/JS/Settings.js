const settingsForm = document.getElementById('settingsForm');
if (settingsForm) { // if exit:
    settingsForm.addEventListener('submit', function(e) { // form submission
        e.preventDefault();
        const formData = new FormData(this);
        // Add form submission logic here
        

        const formDataObj = Object.fromEntries(formData); //to object
        localStorage.setItem('settingsData', JSON.stringify(formDataObj)); // Save data
        console.log('localStorage data:', localStorage.getItem('settingsData'));
        alert('Settings saved successfully!');
    });

}
// Retrieve and populate form on page load:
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

async function submitData(){ // data from form to chatpage
    const textVal = document.getElementById('textInput').value;
    const locationVal = document.getElementById('locationInput').value;

    console.log("Submitting data:", { text: textVal, location: locationVal });


    const form = document.getElementById("settingsForm");
    // tickbox conversion!!
    const userSettings = {
        location: {
            university: $('#university').val(),
            city: $('#city').val(),
            livingSituation: $('#livingSituation').val()
        },
        budget: {
            monthly: $('#monthlyBudget').val()
        },
        transport: {
            preferred: $('#PreferredTransport').val(),
            maxWalking: $('#MaxWalkingDistance').val()
        },
        dietary: {
            preferences: $('#foodPreferences').val(),
            restrictions: dietaryPrefs,
            allergies: $('#allergies').val()
        },
        other: $('#otherInfo').val(),
        lastUpdated: new Date().toISOString()
    };

    localStorage.setItem("userSettings", JSON.stringify(userSettings));

    alert("Settings sucessfully saved!")
    
    
}
submitData();