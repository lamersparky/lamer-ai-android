package com.lamersparky.lamerai.plugins

/** Empty fields are omitted; the model must never invent career facts. */
data class ResumeBuilderInput(
    val fullName: String = "", val targetRole: String = "", val targetCompany: String = "",
    val email: String = "", val phone: String = "", val location: String = "",
    val linkedIn: String = "", val portfolio: String = "", val professionalSummary: String = "",
    val workExperience: String = "", val education: String = "", val skills: String = "",
    val certifications: String = "", val projects: String = "", val volunteerLeadership: String = "",
    val awardsLanguages: String = "", val targetJobDescription: String = "", val additionalInstructions: String = "",
    val resumeFocus: String = "", val formatStyle: String = "Single column", val lengthPreference: String = "2 pages",
    val tone: String = "Professional", val optimizeForAts: Boolean = true, val includeCoverLetter: Boolean = false
) {
    fun toModelPrompt(): String {
        val fields = linkedMapOf(
            "Full name" to fullName, "Target role" to targetRole, "Target company" to targetCompany,
            "Email" to email, "Phone" to phone, "Location" to location, "LinkedIn" to linkedIn,
            "Portfolio" to portfolio, "Professional summary" to professionalSummary, "Work experience" to workExperience,
            "Education" to education, "Skills" to skills, "Certifications" to certifications, "Projects" to projects,
            "Volunteer/leadership" to volunteerLeadership, "Awards/languages" to awardsLanguages,
            "Target job description" to targetJobDescription, "Additional instructions" to additionalInstructions
        ).filterValues { it.isNotBlank() }
        require(fields.isNotEmpty()) { "Enter at least one resume detail." }
        return buildString {
            appendLine("Create an accurate, editable resume from only the facts below. Never invent employers, dates, credentials, skills, achievements, or numerical results. Mark gaps for user review rather than guessing.")
            fields.forEach { (label, value) -> appendLine("$label: $value") }
            appendLine("Focus: $resumeFocus; format: $formatStyle; length: $lengthPreference; tone: $tone; ATS: $optimizeForAts; cover letter: $includeCoverLetter")
        }
    }
}
