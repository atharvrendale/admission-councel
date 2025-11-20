// Prediction form
document.getElementById("predictForm").addEventListener("submit", function (e) {
  e.preventDefault();
  alert("Prediction feature is under development!");
});

// Button hover animations
const buttons = document.querySelectorAll(".btn");
buttons.forEach(btn => {
  btn.addEventListener("mouseenter", () => {
    btn.style.boxShadow = "0 0 15px rgba(11,99,214,0.5)";
    btn.style.transform = "scale(1.05)";
  });
  btn.addEventListener("mouseleave", () => {
    btn.style.boxShadow = "none";
    btn.style.transform = "scale(1)";
  });
});

// Smooth scroll for navbar links
const navLinks = document.querySelectorAll('.navbar a');
navLinks.forEach(link => {
  link.addEventListener('click', function(e){
    e.preventDefault();
    const target = document.querySelector(this.getAttribute('href'));
    target.scrollIntoView({ behavior: 'smooth' });
  });
});

// Get Started button scroll
document.querySelector('.get-started').addEventListener('click', () => {
  const predictor = document.querySelector('#predictor');
  predictor.scrollIntoView({ behavior: 'smooth' });
});
